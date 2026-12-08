"""Deep Web Research specialist subgraph:
Plan Queries -> Search & Credibility Rank -> Selective Deep Fetch & Online Mini-RAG
-> Multi-Hop Evidence & Contradiction Check -> URL-Grounded Distillation.

工作流拓扑：
    START -> plan_queries -> search_and_rank -> fetch_and_rerank -> evaluate_evidence
                                    ▲                                       │
                                    └── (缺口/冲突且未达 max_hops：追查补搜) ──┘
                                                                            │ (充分或达上限)
                                                                            ▼
                                                                         distill -> END
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from typing import Any

from langgraph.graph import END, START, StateGraph

from deep_research.core.llm import invoke_structured
from deep_research.core.schemas import (
    EvidenceNote,
    GroundedClaim,
    WebDistillOutput,
    WebEvidenceCheckOutput,
    WebQueryPlanOutput,
    WebSubQuery,
)
from deep_research.graph.state import SpecialistOutputState, WebResearcherState
from deep_research.prompts.researchers import (
    WEB_EVIDENCE_EVAL_SYSTEM_PROMPT,
    WEB_EVIDENCE_EVAL_USER_TEMPLATE,
    WEB_QUERY_REWRITE_SYSTEM_PROMPT,
    WEB_QUERY_REWRITE_USER_TEMPLATE,
    WEB_RESEARCHER_SYSTEM_PROMPT,
    WEB_RESEARCHER_USER_TEMPLATE,
)
from deep_research.services.interfaces import SearchResult, ServiceContainer
from deep_research.services.search import (
    classify_domain_credibility,
    deduplicate_near_duplicate_results,
    extract_domain,
    fuse_and_rank_web_results,
    normalize_url,
)

logger = logging.getLogger(__name__)


def _serialize_search_result(item: SearchResult, *, fetch_attempted: bool = False) -> dict[str, Any]:
    return {
        "title": item.title,
        "url": item.url,
        "snippet": item.snippet,
        "content": item.content,
        "score": float(item.score),
        "published_date": item.published_date,
        "domain": item.domain or extract_domain(item.url),
        "credibility_tier": item.credibility_tier or "standard",
        "fetched_full_text": bool(item.fetched_full_text),
        "source_query": item.source_query,
        "fetch_attempted": fetch_attempted,
    }


def _deserialize_search_result(item: dict[str, Any]) -> SearchResult:
    return SearchResult(
        title=str(item.get("title", "")),
        url=str(item.get("url", "")),
        snippet=str(item.get("snippet", "")),
        content=str(item.get("content", "")),
        score=float(item.get("score", 0.0)),
        published_date=str(item.get("published_date", "")),
        domain=str(item.get("domain", "")),
        credibility_tier=str(item.get("credibility_tier", "standard")),
        fetched_full_text=bool(item.get("fetched_full_text", False)),
        source_query=str(item.get("source_query", "")),
    )

# 这个函数负责把排好序的网页列表，打包成下游 LLM 能看懂的上下文，同时严格控制 Token 预算
def _build_web_context(
    ranked_items: list[dict[str, Any]],
    *,
    max_chars_per_result: int,
    max_total_chars: int,
) -> tuple[list[dict[str, Any]], str, str]:
    """Assemble budgeted `evidence_pool` (`W1`..`Wn`), formatted LLM context, and `source_ref`."""
    evidence_pool: list[dict[str, Any]] = []
    formatted_blocks: list[str] = []
    refs: list[str] = []
    used_chars = 0

    for idx, item in enumerate(ranked_items, start=1):
        remaining = max_total_chars - used_chars
        if remaining <= 150:
            break

        doc_id = f"W{idx}"
        title = str(item.get("title") or item.get("url") or doc_id).strip()
        url = str(item.get("url") or "").strip()
        domain = str(item.get("domain") or extract_domain(url)).strip()
        tier = str(item.get("credibility_tier") or "standard").strip()
        pub_date = str(item.get("published_date") or "").strip()
        fetched = bool(item.get("fetched_full_text", False))
        source_query = str(item.get("source_query") or "").strip()
        score = float(item.get("score", 0.0))

        # Deep-fetched & passage-reranked items get a slightly higher per-doc budget than raw snippets
        per_doc_limit = int(max_chars_per_result * 1.4) if fetched else max_chars_per_result
        budget = min(per_doc_limit, remaining)
        body = str(item.get("content") or item.get("snippet") or "").strip()
        if len(body) > budget:
            body = body[: max(50, budget - 12)].rstrip() + "...[已截断]"

        mode_tag = "正文精排" if fetched else "搜索摘要"
        date_tag = f" | 发布日期={pub_date}" if pub_date else ""
        header = (
            f"[doc_id={doc_id} | 标题={title} | 域名={domain} | 权威度={tier}"
            f"{date_tag} | 来源类型={mode_tag} | 召回词={source_query} | score={score:.2f}]\n"
            f"URL: {url}"
        )
        block = f"{header}\n内容:\n{body}"

        evidence_pool.append(
            {
                "doc_id": doc_id,
                "title": title,
                "url": url,
                "domain": domain,
                "credibility_tier": tier,
                "published_date": pub_date,
                "fetched_full_text": fetched,
                "source_query": source_query,
                "score": score,
                "content": body,
            }
        )
        formatted_blocks.append(block)
        refs.append(f"[{title}]({url})")
        used_chars += len(block)

    return evidence_pool, "\n\n---\n\n".join(formatted_blocks), " ; ".join(dict.fromkeys(refs))


def build_web_researcher_subgraph(services: ServiceContainer):
    search_cfg = services.settings.search

    # ------------------------------------------------------------------
    # 节点 1：结构化搜索规划（注入当前日期 + 双语关键词 + 时效/频道意图）
    # ------------------------------------------------------------------
    # 把 Planner 给的自然语言子任务，变成 2~3 条结构化的搜索引擎查询，并初始化整个子图的状态
    def plan_queries_step(state: WebResearcherState) -> dict[str, Any]:
        task = state["task"]
        today = date.today().isoformat()
        messages = [
            ("system", WEB_QUERY_REWRITE_SYSTEM_PROMPT),
            (
                "user",
                WEB_QUERY_REWRITE_USER_TEMPLATE.format(
                    current_date=today,
                    task_id=task.task_id,
                    query=task.query,
                    section_title=task.section_title,
                ),
            ),
        ]
        sub_queries: list[WebSubQuery] = []
        try:
            planned = invoke_structured(services.fast_llm, WebQueryPlanOutput, messages)
            seen_lower: set[str] = set()
            for sq in planned.sub_queries:
                clean_q = sq.query.strip()
                if not clean_q or clean_q.lower() in seen_lower:
                    continue
                seen_lower.add(clean_q.lower())
                sub_queries.append(
                    WebSubQuery(
                        query=clean_q,
                        time_range=sq.time_range,
                        topic=sq.topic,
                        intent=sq.intent,
                    )
                )
            sub_queries = sub_queries[: search_cfg.max_queries_per_task]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Web 结构化查询规划失败，回退使用原始查询词: %s", exc)
            sub_queries = []

        if not sub_queries:
            sub_queries = [WebSubQuery(query=task.query)]

        return {
            "hop_count": 0,
            "max_hops": search_cfg.max_search_hops,
            "pending_queries": [sq.model_dump() for sq in sub_queries],
            "executed_queries": [],
            "ranked_results": [],
            "evidence_pool": [],
            "discovered_primary_links": [],
            "is_sufficient": False,
            "missing_aspects": [],
            "contradictions": [],
        }

    # ------------------------------------------------------------------
    # 节点 2：多路搜索 + 跨查询/跨轮 RRF 融合 + 权威度加权 + 单域名多样性控制
    # ------------------------------------------------------------------
    # 
    def search_and_rank_step(state: WebResearcherState) -> dict[str, Any]:
        task = state["task"]
        # 本轮待执行的
        pending = state.get("pending_queries") or []
        # 历史已执行的查询词，避免重复抓取
        executed = list(state.get("executed_queries") or [])
        # 上一轮已经排好序、甚至抓过全文的网页
        prev_ranked = list(state.get("ranked_results") or [])
        # 跳数（第几轮检索）计数器加 1。第一轮时为 1，多跳补充检索时为 2, 3, ...
        hop_count = int(state.get("hop_count", 0)) + 1
        # 存放所有 (查询词, 该查询命中的 SearchResult 列表)，后面统一送去做融合排序
        query_hits: list[tuple[str, list[SearchResult]]] = []
        # 收集本轮搜索过程中发生的异常信息
        errors: list[str] = []

        # 建立一个集合，记录上一轮已经尝试抓取过正文的标准化 URL，防止后续节点重复抓取同一个网页
        prev_attempted_urls: set[str] = set()
        if prev_ranked:
            # 如果上一轮有结果，创建一个字典 prev_grouped，用来按“来源查询词”把旧结果重新分组
            prev_grouped: dict[str, list[SearchResult]] = {}
            # 遍历上一轮的每条结果（序列化后的 dict），取出 URL 并做归一化处理（如去尾斜杠、统一大小写、去跟踪参数等）
            for item in prev_ranked:
                norm_u = normalize_url(str(item.get("url", "")))
                # 如果这条结果之前已经尝试抓取过全文，且归一化 URL 非空，就记入 prev_attempted_urls
                if item.get("fetch_attempted") and norm_u:
                    prev_attempted_urls.add(norm_u)
                # 把字典反序列化回 SearchResult 对象。
                # 按它原本的 source_query（如果没有就兜底用 task.query）归类到 prev_grouped 中。
                sr = _deserialize_search_result(item)
                prev_grouped.setdefault(sr.source_query or task.query, []).append(sr)
            # 把分组后的历史结果以 (查询词, 结果列表) 的形式追加到 query_hits 中，使其参与本轮的融合与重排
            for src_q, items in prev_grouped.items():
                query_hits.append((src_q, items))
        # 提取本轮所有有效查询，并判断是否存在时效敏感意图（供时间衰减加权使用）
        valid_queries: list[tuple[str, str | None, str]] = []
        for q_dict in pending:
            q_str = str(q_dict.get("query", "")).strip()
            if not q_str:
                continue
            time_range = q_dict.get("time_range") or None
            topic = str(q_dict.get("topic") or "general")
            executed.append(q_str)
            valid_queries.append((q_str, time_range, topic))

        time_sensitive = any(tr is not None or tp == "news" for _q, tr, tp in valid_queries)

        def _exec_one_query(
            q_str: str, time_range: str | None, topic: str
        ) -> tuple[str, list[SearchResult] | None, str | None]:
            try:
                try:
                    hits = services.search.search(
                        q_str,
                        max_results=search_cfg.max_results_per_query,
                        time_range=time_range,
                        topic=topic,
                    )
                except TypeError:
                    hits = services.search.search(
                        q_str,
                        max_results=search_cfg.max_results_per_query,
                    )
                return q_str, hits or [], None
            except Exception as exc:  # noqa: BLE001
                return q_str, None, f"[web:{task.task_id}] 查询 '{q_str}' 失败: {exc}"

        # 多条查询并发执行，并按原始顺序写回 query_hits / errors 保证确定性
        if len(valid_queries) == 1 or search_cfg.search_max_workers <= 1:
            for q_str, time_range, topic in valid_queries:
                _q, hits, err = _exec_one_query(q_str, time_range, topic)
                if err:
                    errors.append(err)
                elif hits:
                    query_hits.append((q_str, hits))
        elif valid_queries:
            ordered_results: dict[int, tuple[str, list[SearchResult] | None, str | None]] = {}
            workers = min(len(valid_queries), search_cfg.search_max_workers)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {
                    pool.submit(_exec_one_query, q_str, time_range, topic): idx
                    for idx, (q_str, time_range, topic) in enumerate(valid_queries)
                }
                for fut in as_completed(future_map):
                    idx = future_map[fut]
                    ordered_results[idx] = fut.result()
            for idx in range(len(valid_queries)):
                q_str, hits, err = ordered_results[idx]
                if err:
                    errors.append(err)
                elif hits:
                    query_hits.append((q_str, hits))

        # 多跳一手信源追踪：将上一轮从二手文章中发现的高价值 PDF/权威外链注入融合池
        injected_primary: list[SearchResult] = []
        prior_primary_links = list(state.get("discovered_primary_links") or [])
        if (
            hop_count > 1
            and search_cfg.enable_primary_link_following
            and search_cfg.max_primary_links_per_hop > 0
            and prior_primary_links
        ):
            existing_norms = {
                normalize_url(str(item.get("url", "")))
                for item in prev_ranked
                if item.get("url")
            }
            for link_info in prior_primary_links:
                if len(injected_primary) >= search_cfg.max_primary_links_per_hop:
                    break
                link_url = str(link_info.get("url") or "").strip()
                norm_link = normalize_url(link_url)
                if not link_url or norm_link in prev_attempted_urls or norm_link in existing_norms:
                    continue
                existing_norms.add(norm_link)
                domain = extract_domain(link_url)
                tier, _mult = classify_domain_credibility(
                    domain, blocked_domains=search_cfg.blocked_domains
                )
                if tier == "blocked":
                    continue
                referrer = str(link_info.get("from_title") or link_info.get("from_url") or "")
                injected_primary.append(
                    SearchResult(
                        title=link_url,
                        url=link_url,
                        snippet=f"Primary source link discovered from: {referrer}".strip(),
                        content="",
                        score=0.88,
                        domain=domain,
                        credibility_tier=tier,
                        source_query=f"primary_source:{task.query}",
                    )
                )
            if injected_primary:
                query_hits.append((f"primary_source:{task.query}", injected_primary))

        # 如果既没有历史结果、本轮也没搜到任何命中（query_hits 为空），直接提前返回
        if not query_hits:
            update: dict[str, Any] = {
                "hop_count": hop_count,
                "pending_queries": [],
                "executed_queries": executed,
                "ranked_results": [],
                "evidence_pool": [],
                "discovered_primary_links": [],
                "raw_search_context": "",
                "source_ref": "web_search_error" if errors else "no_web_results",
            }
            if errors:
                update["run_errors"] = errors
            return update

        # 第 1 跳保持配置的 top_k_after_dedup；多跳扩容 2 个名额，让新来源与首跳高分结果共存
        pool_limit = (
            search_cfg.top_k_after_dedup + 2
            if hop_count > 1
            else search_cfg.top_k_after_dedup
        )
        fused = fuse_and_rank_web_results(
            query_hits,
            top_k=pool_limit,
            max_results_per_domain=search_cfg.max_results_per_domain,
            enable_credibility_boost=search_cfg.enable_credibility_boost,
            blocked_domains=search_cfg.blocked_domains,
            enable_time_decay=search_cfg.enable_time_decay,
            time_sensitive=time_sensitive,
            time_decay_half_life_days=float(search_cfg.time_decay_half_life_days),
            enable_content_dedup=search_cfg.enable_content_dedup,
            content_dedup_threshold=search_cfg.content_dedup_threshold,
        )

        serialized = [
            _serialize_search_result(
                sr,
                fetch_attempted=(normalize_url(sr.url) in prev_attempted_urls) or sr.fetched_full_text,
            )
            for sr in fused
        ]
        update = {
            "hop_count": hop_count,
            "pending_queries": [],
            "executed_queries": executed,
            "ranked_results": serialized,
            "discovered_primary_links": [],
        }
        if errors:
            update["run_errors"] = errors
        return update

    # ------------------------------------------------------------------
    # 节点 3：按需并发深度抓全文 + 网页级在线微型 RAG（BM25 + Rerank 精选片段）
    # ------------------------------------------------------------------
    def fetch_and_rerank_step(state: WebResearcherState) -> dict[str, Any]:
        task = state["task"]
        ranked = [dict(item) for item in (state.get("ranked_results") or [])]

        if not ranked:
            return {
                "evidence_pool": [],
                "raw_search_context": "",
                "source_ref": state.get("source_ref", "no_web_results"),
            }

        discovered_links: list[dict[str, Any]] = list(state.get("discovered_primary_links") or [])
        known_urls = {
            normalize_url(str(item.get("url", "")))
            for item in ranked
            if item.get("url")
        }
        known_urls.update(
            normalize_url(str(link.get("url", "")))
            for link in discovered_links
            if link.get("url")
        )

        fetcher = services.web_fetcher
        if search_cfg.enable_deep_fetch and fetcher is not None and search_cfg.fetch_top_k > 0:
            # Pick top-K ranked URLs that haven't been fetched yet
            candidates_idx: list[int] = []
            for idx, item in enumerate(ranked):
                if len(candidates_idx) >= search_cfg.fetch_top_k:
                    break
                if item.get("fetch_attempted") or item.get("fetched_full_text"):
                    continue
                if str(item.get("url", "")).strip():
                    candidates_idx.append(idx)

            if candidates_idx:
                target_urls = [str(ranked[i]["url"]) for i in candidates_idx]
                try:
                    fetched_map = fetcher.fetch_many(
                        target_urls,
                        timeout_seconds=search_cfg.fetch_timeout_seconds,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Web 批量深度抓取异常，保留搜索引擎摘要继续: %s", exc)
                    fetched_map = {}

                for i in candidates_idx:
                    item = ranked[i]
                    item["fetch_attempted"] = True
                    url = str(item["url"])
                    page = fetched_map.get(url)
                    if page is None or not page.success or not page.content.strip():
                        continue

                    # Collect high-value outbound primary links (PDF/official/paper) for multi-hop follow-up
                    if search_cfg.enable_primary_link_following and page.outbound_links:
                        for link_url in page.outbound_links:
                            norm_l = normalize_url(link_url)
                            if not norm_l or norm_l in known_urls:
                                continue
                            known_urls.add(norm_l)
                            discovered_links.append(
                                {
                                    "url": link_url,
                                    "from_url": url,
                                    "from_title": page.title or str(item.get("title", "")),
                                }
                            )

                    # Online Mini-RAG: select the highest-relevance passages from the full page
                    focus_query = f"{task.query} {item.get('source_query', '')}".strip()
                    try:
                        passages = fetcher.extract_relevant_passages(
                            query=focus_query,
                            page_text=page.content,
                            max_passages=search_cfg.passages_per_page,
                            chunk_size=search_cfg.web_chunk_size,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("网页正文在线选段失败，回退至截取前文: %s", exc)
                        passages = [page.content[: search_cfg.max_chars_per_result]]

                    if passages:
                        item["content"] = "\n\n[...]\n\n".join(passages)
                        item["fetched_full_text"] = True
                    if page.published_date and not item.get("published_date"):
                        item["published_date"] = page.published_date
                    if page.title and (not item.get("title") or item["title"] == url):
                        item["title"] = page.title

        # 抓完正文后再执行一次正文级近重复去重，折叠跨站转载/一稿多发
        if search_cfg.enable_content_dedup and len(ranked) > 1:
            ranked = deduplicate_near_duplicate_results(
                ranked,
                similarity_threshold=search_cfg.content_dedup_threshold,
            )

        evidence_pool, context, source_ref = _build_web_context(
            ranked,
            max_chars_per_result=search_cfg.max_chars_per_result,
            max_total_chars=search_cfg.max_total_context_chars,
        )
        return {
            "ranked_results": ranked,
            "evidence_pool": evidence_pool,
            "discovered_primary_links": discovered_links,
            "raw_search_context": context,
            "source_ref": source_ref,
        }

    # ------------------------------------------------------------------
    # 节点 4：迭代多跳证据充分性 & 跨来源冲突自检
    # ------------------------------------------------------------------
    def evaluate_evidence_step(state: WebResearcherState) -> dict[str, Any]:
        task = state["task"]
        hop_count = int(state.get("hop_count", 1))
        max_hops = int(state.get("max_hops", search_cfg.max_search_hops))
        context = state.get("raw_search_context", "")

        if hop_count >= max_hops or not context:
            return {"is_sufficient": True, "pending_queries": []}

        executed = state.get("executed_queries") or []
        executed_lower = {q.strip().lower() for q in executed}
        today = date.today().isoformat()

        messages = [
            ("system", WEB_EVIDENCE_EVAL_SYSTEM_PROMPT),
            (
                "user",
                WEB_EVIDENCE_EVAL_USER_TEMPLATE.format(
                    current_date=today,
                    task_id=task.task_id,
                    query=task.query,
                    executed_queries=executed,
                    search_context=context,
                ),
            ),
        ]

        try:
            check = invoke_structured(services.fast_llm, WebEvidenceCheckOutput, messages)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Web 证据自检失败，直接进入提炼阶段: %s", exc)
            return {"is_sufficient": True, "pending_queries": []}

        if check.is_sufficient or not check.followup_queries:
            return {
                "is_sufficient": True,
                "missing_aspects": check.missing_aspects,
                "contradictions": check.contradictions,
                "pending_queries": [],
            }

        followups: list[dict[str, Any]] = []
        for fq in check.followup_queries[:2]:
            clean_q = fq.query.strip()
            if not clean_q or clean_q.lower() in executed_lower:
                continue
            executed_lower.add(clean_q.lower())
            followups.append(
                WebSubQuery(
                    query=clean_q,
                    time_range=fq.time_range,
                    topic=fq.topic,
                    intent=fq.intent,
                ).model_dump()
            )

        return {
            "is_sufficient": not bool(followups),
            "missing_aspects": check.missing_aspects,
            "contradictions": check.contradictions,
            "pending_queries": followups,
        }

    def route_after_eval(state: WebResearcherState) -> str:
        """若证据不充分且存在新追查查询且未超最大轮数，回环补搜；否则进入 Distill。"""
        if (
            not state.get("is_sufficient", True)
            and state.get("pending_queries")
            and int(state.get("hop_count", 1)) < int(state.get("max_hops", search_cfg.max_search_hops))
        ):
            return "search_and_rank"
        return "distill"

    # ------------------------------------------------------------------
    # 节点 5：URL 级强溯源提炼（代码侧严格校验 doc_id 并回填真实 URL/元数据防假链）
    # ------------------------------------------------------------------
    def distill_step(state: WebResearcherState) -> dict[str, Any]:
        task = state["task"]
        source_id = f"web_{task.task_id}"
        context = state.get("raw_search_context", "")
        evidence_pool = state.get("evidence_pool") or []

        if not context or not evidence_pool:
            note = EvidenceNote(
                source_id=source_id,
                task_id=task.task_id,
                agent_type="web",
                source_ref=state.get("source_ref", "none"),
                key_findings="未检索到相关外部公开资料。",
                raw_quotes=[],
                grounded_claims=[],
                status="not_found",
            )
            return {"research_notes": [note]}

        contradictions = state.get("contradictions") or []
        contradictions_text = "\n".join(f"- {c}" for c in contradictions) if contradictions else "无"

        messages = [
            ("system", WEB_RESEARCHER_SYSTEM_PROMPT),
            (
                "user",
                WEB_RESEARCHER_USER_TEMPLATE.format(
                    task_id=task.task_id,
                    query=task.query,
                    section_title=task.section_title,
                    contradictions=contradictions_text,
                    search_context=context,
                ),
            ),
        ]
        distilled = invoke_structured(services.fast_llm, WebDistillOutput, messages)

        # 建立真实网页池查表：所有 URL/标题/发布时间/权威度 100% 由代码回填，严禁 LLM 伪造链接！
        real_doc_map: dict[str, dict[str, Any]] = {
            str(item["doc_id"]).upper(): item for item in evidence_pool
        }
        grounded_claims: list[GroundedClaim] = []
        for draft in distilled.claims:
            did = draft.doc_id.strip().upper()
            real = real_doc_map.get(did)
            if real is None:
                logger.warning("Web Distill 输出了不存在的 doc_id '%s'，已作为幻觉拦截丢弃。", draft.doc_id)
                continue
            claim_txt = draft.claim.strip()
            ev_txt = draft.evidence_text.strip()
            if not claim_txt or not ev_txt:
                continue

            real_url = str(real.get("url", ""))
            real_domain = str(real.get("domain") or extract_domain(real_url))
            tier = str(real.get("credibility_tier") or classify_domain_credibility(real_domain)[0])
            grounded_claims.append(
                GroundedClaim(
                    claim=claim_txt,
                    evidence_text=ev_txt,
                    file_id=real_domain,
                    chunk_id=did,
                    url=real_url,
                    title=str(real.get("title", "")),
                    published_date=str(real.get("published_date", "")),
                    credibility_tier=tier,
                    source_query=str(real.get("source_query", "")),
                    relevance_score=float(real["score"]) if real.get("score") is not None else None,
                )
            )

        status = distilled.status
        if not grounded_claims and status == "found":
            status = "not_found"

        raw_quotes = [gc.evidence_text for gc in grounded_claims]
        if grounded_claims:
            cited_refs = [f"[{gc.title or gc.url}]({gc.url})" for gc in grounded_claims if gc.url]
            final_source_ref = " ; ".join(dict.fromkeys(cited_refs)) or state.get("source_ref", "web")
        else:
            final_source_ref = state.get("source_ref", "web")

        note = EvidenceNote(
            source_id=source_id,
            task_id=task.task_id,
            agent_type="web",
            source_ref=final_source_ref,
            key_findings=distilled.key_findings,
            raw_quotes=raw_quotes,
            grounded_claims=grounded_claims,
            status=status,
        )
        return {"research_notes": [note]}

    graph = StateGraph(WebResearcherState, output_schema=SpecialistOutputState)
    graph.add_node("plan_queries", plan_queries_step)
    graph.add_node("search_and_rank", search_and_rank_step)
    graph.add_node("fetch_and_rerank", fetch_and_rerank_step)
    graph.add_node("evaluate_evidence", evaluate_evidence_step)
    graph.add_node("distill", distill_step)

    graph.add_edge(START, "plan_queries")
    graph.add_edge("plan_queries", "search_and_rank")
    graph.add_edge("search_and_rank", "fetch_and_rerank")
    graph.add_edge("fetch_and_rerank", "evaluate_evidence")
    graph.add_conditional_edges(
        "evaluate_evidence",
        route_after_eval,
        {"search_and_rank": "search_and_rank", "distill": "distill"},
    )
    graph.add_edge("distill", END)
    return graph.compile()
