---
layout: post
title: "What Happens to Data Analytics After AGI?"
seo_title: "The Future of Data Analytics After AGI"
subtitle: "Three left shifts define the future of data analytics: agents execute, agents decide, and agents direct."
date: 2026-11-30
last_modified_at: 2026-12-12
authors:
  - shreya-shankar
permalink: /blog/analytics-after-agi/
typora-root-url: ..
outline: true
sitemap: true
keywords:
  - future of data analytics
  - data analytics after AGI
  - AI agents
  - context layer
  - trace analytics
  - Full Stack Data Lab
image:
  path: /assets/blog/analytics-after-agi/social-preview.png
  width: 2400
  height: 1260
  alt: "What Happens to Data Analytics After AGI?: a figure of three left shifts, where agents take on one more level of responsibility at a time, from executing analysis to directing the questions."
description: "AI agents change the future of data analytics after AGI in three left shifts—agents execute, decide, and direct—across trust, data systems, and governance."
---

<nav class="post-toc" aria-label="Table of contents">
<strong>Contents</strong>
<ol>
  <li><a href="#where-we-are">Where We Are.</a>
    <ol>
      <li><a href="#how-analytics-works-today">How Analytics Works Today.</a></li>
      <li><a href="#thesis-at-least-three-left-shifts">Thesis: At Least Three “Left Shifts”.</a></li>
    </ol>
  </li>
  <li><a href="#shift-1-agents-execute">Shift 1: Agents Execute.</a>
    <ol>
      <li><a href="#the-lead-up">The Lead-Up.</a></li>
      <li><a href="#what-happened--solutions-that-frontier-players-built">What Happened / Solutions that Frontier Players Built.</a></li>
    </ol>
  </li>
  <li><a href="#shift-2-agents-decide">Shift 2: Agents Decide.</a>
    <ol>
      <li><a href="#the-lead-up--the-shift">The Lead-Up &amp; The Shift.</a></li>
      <li><a href="#trust-and-communicating-work-users-can-trust">Trust and Communicating Work Users Can Trust.</a></li>
      <li><a href="#ultra-high-throughput-infrastructure">Ultra-High-Throughput Infrastructure.</a></li>
      <li><a href="#governance-for-autonomous-agent-teams">Governance for Autonomous Agent Teams.</a></li>
    </ol>
  </li>
  <li><a href="#shift-3-agents-direct">Shift 3: Agents Direct.</a>
    <ol>
      <li><a href="#the-lead-up--the-shift-1">The Lead-Up &amp; The Shift.</a></li>
      <li><a href="#co-optimizing-the-model-the-harness-and-the-data-system">Co-Optimizing the Model, the Harness, and the Data System.</a></li>
      <li><a href="#a-new-intent-layer">A New “Intent Layer”.</a></li>
      <li><a href="#cultivating-original-ideas">Cultivating Original Ideas.</a></li>
    </ol>
  </li>
  <li><a href="#conclusion-now-is-a-fantastic-time-to-build">Conclusion: Now Is a Fantastic Time to Build.</a></li>
  <li><a href="#acknowledgements">Acknowledgements.</a></li>
  <li><a href="#notes">Notes.</a></li>
</ol>
</nav>

## Where We Are

- AI agents already beat most data engineers at writing SQL and building pipelines, and often even beat humans at reasoning about data.
  - There is a lot of anxiety right now about whether AI agents make data work obsolete.
  - At the same time, execs and business leaders have never been more excited about data, because they see that AI only works on top of well-organized data.
  - I firmly believe **agents are opening the biggest greenfield frontier in data analytics we have ever seen.**
  - Everyone in data can feel an exciting, massive shift ahead, yet nobody has a clear map.
- Assuming we have entered a **"post-AGI" world** (where agents do almost all engineering and knowledge work faster and better than humans), what will the future of data analytics look like? I attempt to map out a vision.
  - **Why am I writing this?** I want my motivations to be clear: this is not DevRel. I am not selling a product. As an incoming professor, I care about two things: training the next generation of data engineers and scientists, and helping our whole field build a bright future, beyond any one research project or tool.
  - Many brilliant people worry about their future as AI progresses so quickly. I hope this article inspires them that there are indeed interesting and important directions to work on.
  - Every problem on the roadmap below either (1) emerges only once agents are capable enough to act autonomously, or (2) grows more urgent as agent adoption scales. **No problem disappears with stronger models.**

### How Analytics Works Today

- What is data analytics? Analytics is the practice of using data to make good business decisions.
  - The goal of systems for analytics is: _to accelerate making good business decisions._
- Data analytics is hard to automate; we will likely solve P vs. NP before we empower every organization to do analytics well. Why is data analytics hard?
  - Data analytics is fundamentally an _epistemological_ (truth-seeking) and _social_ (consensus-building) problem: teams seek truth and consensus in a world where knowledge often only emerges from careful experiments, many of which fail.
  - Uncovering truth is hard because enterprise data is messy, and building consensus requires deep trust across people with competing goals.
  - Testing enough hypotheses over huge datasets to discover truth is so hard it spawned one of the biggest software industries in history—databases.
    - Database software brought in an estimated $140 billion in revenue in 2025, with gross margins above 70%.<sup><a href="#note-1">1</a>, <a href="#note-2">2</a></sup>
- How has analytics worked so far? Organizations (orgs) have structured the entire data lifecycle around _human attention and cognitive limits_, from team roles down to the systems teams use.<sup><a href="#note-3">3</a>, <a href="#note-4">4</a></sup>
  - No single person can span the entire lifecycle from raw data infrastructure to business decisions, so teams specialize into distinct human roles and handoffs.<sup><a href="#note-5">5</a></sup>
  - Human limitations therefore dictate _what_ systems to build—this is the right design principle, because _human capabilities stay far more static than machine (such as AI) capabilities_.
    - Engineers then optimize _how_ to build the systems — often around technology's limitations (such as disk I/O or network bandwidth).
  - <details markdown="1">
    <summary markdown="span" data-show="Show how"><span class="tag tag-example">Example</span> Visual BI (Business Intelligence) dashboards illustrate how human limits shape modern analytical data systems.</summary>

      - Coming up with good hypotheses is hard for humans and requires slow _System 2_ (deliberate) reasoning.
      - Visual BI charts offload anomaly spotting onto fast _System 1_ (effortless) perception, making _hypothesis generation fast_ while deeper exploration and testing stay slow.
      - Modern data infrastructure—including faster OLAP engines and pre-computed materialized views—evolved to power sub-second visual dashboards.

    </details>
- Future post-AGI analytics systems will—and should—still be designed around human limitations, just as analytics systems have always been.
  - Orgs should definitely _not_ design around today's AI limitations, especially as AI capabilities are improving far faster than past technologies.

### Thesis: At Least Three "Left Shifts"

<figure id="figure-1" style="width: min(52rem, calc(100vw - 3rem));">
  <img src="{{ '/assets/blog/analytics-after-agi/left-shifts.svg' | relative_url }}" alt="Three left shifts in data analytics. Four levels of responsibility run from setting high-level objectives and taste, to directing the questions, to enumerating hypotheses and deciding, to executing analysis and pipelines. Before AI, humans lead all levels. In Shift 1, agents execute. In Shift 2, agents decide. In Shift 3, agents direct the questions.">
</figure>

- Data analytics will evolve through at least _three "left shifts"_ up the levels of responsibility, moving humans progressively upstream from manual execution toward higher-level direction.
  - High-level business objectives sit at the top level of responsibility, on the far left, while running pipelines and analysis sit at the most hands-on level, on the far right; a **"left shift"** (moving responsibility earlier in a pipeline, as in software engineering) hands the most hands-on remaining level to AI agents as human attention becomes the bottleneck.
  - Orgs cannot pause operations to redesign from scratch, so change happens incrementally—one step left at a time.
- The central challenge ahead is enabling each left shift without _overworking humans_ or building a _slop factory_ (a pipeline generating huge volumes of plausible yet untrustworthy output).
  - Paradox: The promise of AI is that humans will work _less_ and have more personal time, because agents can do the work. In reality, today's most productive agent users work more than usual to supervise their agents.
- <span class="tag tag-example">Example</span> Here's an illustrative Go-To-Market (GTM) example across all four levels. We will use this example for the remainder of the article.
  - **Before AI:** A marketing lead notices enterprise signups dipped in Q3. They want to understand why. They ask an analyst to build a funnel dashboard. They wait two days for this dashboard.
  - **Shift 1 (Agents Execute):** The marketing lead asks an AI agent to build a dashboard. They get the dashboard back in 5 minutes. They slice and dice the data, immediately exposing conflicting “qualified lead” definitions, and update the semantic and context layers (see [Shift 1](#what-happened--solutions-that-frontier-players-built) to learn more).
  - **Shift 2 (Agents Decide):** The marketing team gives an agent team one clear target—“go recover the Q3 signups.” The agents hypothesize why signups dipped and run parallel campaigns to test each hypothesis. The agents learn which campaigns work over time. The marketing team reads a summary of what the agents tried and what worked, instead of approving each campaign.
  - **Shift 3 (Agents Direct):** By now, agents run and learn from campaigns on their own. Here, the marketing leader only sets growth goals and _taste_ (brand objectives and out-of-distribution human judgment). The agents choose which questions to pursue, such as which buyer objections are emerging, and propose new experiments themselves.
- In successful orgs, everyone will be able to "do analytics." Fewer decisions will be vibes-based; more decisions will be data-driven.
  - **Agents will clearly raise the floor:** anyone can get a reliable answer to a data question. **Will agents raise the ceiling as well, and how?**
  - It is unclear whether, post-AGI, everyone will do analytics equally well, or whether orgs will still deem some humans "experts" at the dark and mystical art of data analytics.<sup><a href="#note-6">6</a></sup>
  - I suspect a hierarchy of excellence in data-driven decision-making will remain, because good decisions are relative: when every org has the same agents, the best decisions are the ones that beat what everyone else's agents find.
  - Shifts 1 and 2 mostly describe floor-raising work (e.g., context layers, evals, and governance make every answer more trustworthy). Shift 3 is more about raising the ceiling, through original human ideas.

## Shift 1: Agents Execute

### The Lead-Up

- **What triggered Shift 1?** Before AI, business teams waited days for analysts to build custom pipelines and reports. Unsurprisingly, people just asked agents all their data questions, rather than asking a data analyst to build anything—and orgs immediately saw wins.<sup><a href="#note-7">7</a></sup>
  - Agents ran queries at massive volume, generating an unprecedented number of dashboards and dbt pipelines (echoing Tristan Handy's prediction in _Five things I believe about the future of analytics_).<sup><a href="#note-8">8</a></sup>
- However, analytical workflows still broke at scale, mostly from messy enterprise data rather than agent mistakes: asking far more questions simply exposed inconsistencies already hiding in the warehouse.
  - <span class="tag tag-example">Example</span> Naively giving agents past queries and answers did not work. Anthropic's agent answered 21% of analytics questions correctly on its own. Giving the agent raw access to thousands of prior queries changed accuracy by < 1%.<sup><a href="#note-9">9</a></sup>
  - <span class="tag tag-example">Example</span> Apparently 97% of enterprises report some disruption to AI or analytics initiatives.<sup><a href="#note-10">10</a></sup> 41% of orgs already use agentic AI in production, yet only 15% feel fully prepared to support it (whatever that means).<sup><a href="#note-11">11</a></sup>
  - On the bright side, exposing inconsistencies pushed data teams to clean up their most important data sources and bring more rigor to data curation.

### What Happened / Solutions that Frontier Players Built

1. <span class="tag tag-idea">Solution</span> **A context layer**
   - The concept of a "semantic layer" was popularized even prior to AI. A semantic layer (e.g., LookML, dbt MetricFlow) maps business metrics to exact SQL formulas and official joins.
   - A _context layer_ seems to be a semantic layer with additional informal knowledge that analysts learn on the job—e.g., deprecated tables, metric breaks, synonyms, and diagnostic "skills."
     - <span class="tag tag-example">Example</span> MotherDuck stores its context layer, called Guides, in the warehouse itself, versioned and queryable like any other table.<sup><a href="#note-12">12</a></sup>
   - <details markdown="1">
     <summary markdown="span" data-show="Show example semantic and context layers"><span class="tag tag-example">Example</span> Suppose signups drop 18% in Q3. An agent with only a semantic layer computes the 18% drop accurately and blames lower ad spend. An agent with a context layer knows the signup definition changed on August 12 and runs the team's standard checks to rule out a measurement break before blaming ads.</summary>

     <p class="code-label"><strong>Semantic Layer</strong> (deterministic, SQL-compilable)</p>

     ```yaml
     semantic_model: crm_leads
     table: prod.gtm.fct_leads
     dimensions: [segment, created_date]
     measures:
       - name: qualified_leads
         agg: count_distinct
         expr: case when lead_score >= 80 and is_test_account = false
               then lead_id end
     ```

     <p class="code-label"><strong>Context Layer</strong> (informal operational knowledge + skills)</p>

     ```markdown
     - Deprecated table: Ignore raw.salesforce_leads_v1; always query
       prod.gtm.fct_leads.
     - Historical break: On Aug 12, 2026, Sales raised enterprise lead_score
       from 70 to 80; any Q3 vs. Q2 comparison must account for the scoring
       change before blaming ad spend.
     - Synonyms: "MQLs" and "enterprise signups" both map to qualified_leads
       (segment = 'enterprise').
     - Skill (diagnosing a signup dip): Check #gtm-ops Slack and recent dbt PRs
       for scoring/sync changes, then slice by channel and check Gong
       transcripts for buyer objections.
     ```

     </details>
   - One challenge, as Ian Macomber describes in his fantastic article _The Shape and Feel of the Post-AI Data Stack_, is that consensus is now the “scarce resource,” because agreeing on shared definitions takes human attention.<sup><a href="#note-13">13</a></sup> Teams must keep the human effort of building consensus small while keeping the context layer complete and consistent.
   - **How do agents interact with the context layer and the data?** Orgs built MCP (Model Context Protocol) tools for agents—and designed them specifically for querying and reasoning over data.
     - <span class="tag tag-example">Example</span> Datadog's first MCP tools returned raw API responses, so one request for logs could fill an agent's context window. Datadog's new MCP tools let agents write SQL to select only the data they need, which made some runs about 40% cheaper.<sup><a href="#note-14">14</a></sup>
     - <span class="tag tag-example">Example</span> MotherDuck's MCP server separates tools for reading (`query`) and writing (`query_rw`).<sup><a href="#note-15">15</a></sup>
2. <span class="tag tag-idea">Solution</span> **Automatically maintaining context with agents:** Orgs found it hard to keep context files up to date by hand as schemas and definitions changed, so frontier data teams use background curator agents to do it.
   - <span class="tag tag-example">Example</span> Anthropic's accuracy fell from 95% to 65% in one month without any maintenance of its context layer.<sup><a href="#note-9">9</a></sup>
   - <span class="tag tag-example">Example</span> Hex's Knowledge Engine runs a nightly curator agent over past threads and guides to build a knowledge graph, and it rates each piece of knowledge on a scale from Verified to Debunked.<sup><a href="#note-16">16</a></sup>
   - <span class="tag tag-example">Example</span> LangChain's Knowledge Factory also uses a background curator agent that turns agent traces into reusable skills.<sup><a href="#note-17">17</a></sup>
   - <span class="tag tag-example">Example</span> OpenAI's internal data agent rebuilds its context every day from table usage and past employee queries.<sup><a href="#note-18">18</a></sup>
   - Automated maintenance anecdotally works best when curator agents fill in _structured fields_ instead of free-form text.<sup><a href="#note-19">19</a></sup> Curator agents can draw on all available signals, such as query logs, PR diffs, traces, and docs.
     - <span class="tag tag-example">Example</span> Anthropic's agent improved once the team distilled past queries into structured reference docs for each domain. Raw access to the same queries barely helped.<sup><a href="#note-9">9</a></sup>
     - <span class="tag tag-example">Example</span> Snowflake's Semantic View Autopilot turns query history into structured metric definitions for people to review.<sup><a href="#note-20">20</a></sup>
3. <span class="tag tag-idea">Solution</span> **Evals:** How could orgs trust agents to complete data tasks correctly? Frontier orgs curate _evals_—a fixed suite of real business questions and tasks—and ship changes only when eval scores improve.
   - An eval consists of _tasks_. Each task pairs a prompt (such as a business question) with a rubric for checking the agent's answer. Orgs run each task _k_ times and measure how often the agent passes.
     - Orgs anecdotally do not use the textbook pass@k (the probability that at least one of _k_ trials passes).<sup><a href="#note-21">21</a></sup> Instead, orgs count how many of the _k_ trials pass and average the pass rate across tasks.
   - <span class="tag tag-example">Example</span> Hex's evals grade both the agent's final answer and whether the agent used the right resources, such as a specific semantic model.<sup><a href="#note-22">22</a></sup>
   - <span class="tag tag-example">Example</span> Anthropic's internal evals tracked its agent's accuracy as it rose from 21% to over 95%.<sup><a href="#note-9">9</a></sup>
   - Good evals often use deterministic rubrics, such as automated checks on a table's schema and freshness. Agents should definitely not grade their own work.<sup><a href="#note-23">23</a></sup>
4. <span class="tag tag-idea">Solution</span> **Enforcing governance at the lowest layer:** Where should orgs enforce data permissions for agents? Connecting an AI agent under one shared admin account breaks existing RBAC (Role-Based Access Control), so strong Shift 1 architectures push permission enforcement down to the lowest existing layer instead of inventing a new permission system.
   - First, the agent acts as the user who asked the question and inherits their permissions via On-Behalf-Of (OBO) authorization.<sup><a href="#note-24">24</a></sup>
   - Then the org's existing permission rules decide what the agent can see, exactly as they would for the user. Orgs already keep the rules in the data warehouse (which roles can read which tables and rows) and in their cloud provider's IAM (Identity and Access Management) system, which controls who can use which cloud services and files.<sup><a href="#note-25">25</a></sup>
     - <span class="tag tag-example">Example</span> BigQuery's agents inherit BigQuery's existing permissions, so users only query data they are authorized to see.<sup><a href="#note-26">26</a></sup>
   - Consequently, orgs whose data already lives in a warehouse have an early edge in Shift 1 because row- and column-level permissions already exist.
5. <span class="tag tag-idea">Solution</span> **Generated reports and apps:** Static dashboards gave way to reports and small apps that agents build on demand over live data.
   - <span class="tag tag-example">Example</span> MotherDuck's Dives let an agent turn a natural-language question into an interactive visualization that queries the warehouse in real time.<sup><a href="#note-27">27</a></sup>


- **Where Shift 1 ends:** Leading orgs are just reaching the end of Shift 1 today, while most orgs are still somewhere in the middle of it.
- Fast-moving orgs like Ramp seem to have completed Shift 1 internally far ahead of most orgs and are already packaging turnkey products like Ramp Glass, an AI workspace Ramp now offers to other companies.<sup><a href="#note-28">28</a></sup>
  - Still, turnkey products may not transfer cleanly to every org, because building context and evals firsthand may be what actually teaches orgs to use AI effectively.
  - We will learn a lot watching how such products evolve.

## Shift 2: Agents Decide

### The Lead-Up & The Shift

- **What triggers Shift 2?** Shift 1 agents mostly work in "push" mode: a person prompts an agent with a question and reviews the answer. Push mode works well thanks to evals, and its success emboldens orgs to let agents run on their own.
  - Autonomous agents work in "pull" mode: agents produce dozens of charts and analyses overnight and leave the insights for people to pull later (h/t Hamilton Ulmer for this push v pull framing).
  - Pulled insights are far more error-prone, and _human attention_ becomes the bottleneck again as people drown in dashboards and manually act on every insight.
  - Moreover, agents by this point are running most of an org's day-to-day workflows, so agent _traces_ (i.e., records of agent reasoning and queries, including human overrides) accumulate into some of the most valuable business data an org owns.
- **The Shift:** Human teams hand agent teams higher-level questions, and the agents make the decisions. Agents enumerate hypotheses, run parallel experiments (such as A/B tests and GTM campaigns), observe live outcomes, and learn over time.
  - Moving from Shift 1 to Shift 2 breaks old assumptions—and opens new "greenfield" design frontiers, which the next sections cover one by one.

#### Trust and Communicating Work Users Can Trust

- **Why do Shift 1 trust mechanisms break?** Shift 1 evaluated fixed, closed-ended tasks ("did the agent compute Q3 signups right?"), whereas Shift 2 agent teams run open-ended analyses and make judgment calls that have no single right answer.
  - People still need genuine conviction in _why_ an agent team reached a conclusion before acting on it—even when every SQL query written by an agent is technically correct.
  - Dashboards were built for a person exploring data by hand, not for making sense of thousands of automated analyses and experiments.
- **What replaces static evals and dashboards in Shift 2?**
  1. **Shift evals "left" onto the jobs that build the context layer:** Shift 1 evals tested routine jobs, like building a dashboard. Shift 2 agents run too many one-off experiments to test each one, so orgs test the context layer that every experiment depends on.
     - <span class="tag tag-example">Example</span> Suppose the GTM agents run dozens of campaigns, and each campaign measures success by counting "qualified leads." If the context layer had an outdated definition of a qualified lead, every campaign result would be wrong. An org would therefore test once that the curator agent updates the definition of "qualified leads" whenever Sales changes it, instead of testing each campaign.
  2. **Keep data and context consistent across long-running swarms:** Swarms run for hours or days while underlying tables and context layers keep changing mid-run, exposing agents in the same swarm to conflicting numbers and definitions.
     - <span class="tag tag-example">Example</span> Suppose two agents in a GTM swarm plan the same campaign. One agent reads the conversion numbers before new sales data arrives, and the other reads them after. The two agents would then plan the campaign from different numbers.
     - **How can orgs keep data and context consistent mid-run?** Naive read replicas probably work for short Shift 1 queries, but replicas fail for long-running swarms because replicas track live updates.
       - <span class="tag tag-idea">Solution idea</span> One idea is to repurpose database versioning and time-travel functionality across both data and context so every agent in a swarm sees one consistent view.
       - <span class="tag tag-idea">Solution idea</span> Another approach is to use change data capture (CDC) (a live stream of data and context updates).
         - We could have "monitor" agents watch the CDC stream and smartly notify only the sub-agents affected by a relevant change.
     - Off-the-shelf "memory for knowledge work" approaches will not cut it; data teams will come up with their own solutions.
  3. **Evaluate conclusions at runtime:** Good, consistent context is not enough—orgs still need to trust an agent's _reasoning_ on novel analyses.
     - With so many experiments running, orgs will once again struggle to reach consensus on what is true, because different agents can reach conflicting conclusions from the same data.
     - **How can orgs decide which agent conclusions to trust?**
       - <span class="tag tag-idea">Solution idea</span> We need to develop runtime "what-if" sensitivity checks to test whether a conclusion is steady/consistent across small variations (such as shifting date windows or metric filters)—raising confidence when variations agree and flagging wild swings automatically.
       - <span class="tag tag-idea">Solution idea</span> Another solution idea is to keep a set of “verified” analyses that agents can check intermediate numbers against when doing new analyses. This is how humans build trust in numbers, too. (h/t Hamel Husain)
       - Any solution here can probably live in the agent harness.
  4. **Present agent work so humans can review and trust it:** Agents do not need visual dashboards (agents can query raw tables and materialized views directly), yet humans still need to review what agents did.
     - Dumping long reasoning reports or flooded dashboards forces people into slow, exhausting review with no quick way to spot what matters or looks off.
     - **How should agents summarize massive amounts of analysis for humans?**
       - <span class="tag tag-idea">Solution idea</span> We need to study how humans skim and verify large volumes of AI-generated analysis (building on [Five Principles for Generating Readable AI Text in Bulk](https://fsdatalab.github.io/blog/agent-text-at-scale/)) and encode the findings into reporting guidelines for agents.
       - Having people read AI-written analysis, especially prose, is probably the wrong answer. Operators are used to scanning large numbers of graphs and have a "fingertip feel" (h/t Hamilton Ulmer) for the business.
     - **What replaces dashboards as the place where humans make decisions?** Shift 1 reports and apps still answer one question at a time. Decision tools may need to change shape as agents and people work, and nobody knows what they will look like yet.
  5. **Trust as data analytics is fully democratized:** In Shift 1, everyone in an org, not just analysts, started asking agents data questions. **How does trust change as a result of democratization?** (h/t Hamilton Ulmer for this fantastic comment)
     - On one end of the spectrum, non-experts may over-rely on agents, i.e., act on analyses they cannot verify. On the other end, experts may show extreme skepticism and distrust any analysis they did not build.
     - Orgs need systems and processes that build trust across the whole spectrum.
     - We can turn to one of my favorite CSCW data science papers for inspiration on how people trust data science.<sup><a href="#note-29">29</a></sup> In the paper, Passi and Jackson studied a corporate data science team, and their key insight was that trust arises from negotiation and translation between data scientists and business teams. Business teams trusted results not because they could validate the results themselves, but because data scientists translated the results into business terms and vouched for them.
     - **How can orgs operationalize Passi and Jackson's insight?**
       - <span class="tag tag-idea">Solution idea</span> Orgs can address non-experts' overreliance by keeping a set of analyses that experts have verified. For each new analysis, the agent then cites the verified analyses with similar reasoning, similar data sources, or both.
       - <span class="tag tag-idea">Solution idea</span> Orgs can address experts' skepticism and distrust in AI slop by giving experts visibility into what everyone—including non-experts—does with AI, such as which questions non-experts ask and which analyses they act on.
       - I am really excited to see what new CSCW practices emerge here.

#### Ultra-High-Throughput Infrastructure

- **Why do Shift 2 swarms hit extreme inefficiencies?** Agent teams running massive volumes of parallel experiments over structured and unstructured data (including traces) burn enormous amounts of tokens and time under naive workflows—requiring _ultra-high-throughput data infrastructure_.
  - Critics raise a _Bitter Lesson_ objection (arguing smarter, faster models will make data infrastructure obsolete), yet curating context and optimizing execution will always cut latency and cost.
- What will we do about it? We need to work on the following:
  1. **High-throughput querying across structured and unstructured data:** Writing imperative scripts from scratch is wildly token-inefficient, whereas SQL is token-efficient yet leaves out unstructured text and multimodal context.
     - **How can agents query both structured and unstructured data at high throughput?**
       - <span class="tag tag-idea">Solution idea</span> One solution to query both structured and unstructured data is to extend SQL with AI functions—an approach already taking off across major data warehouse vendors (Databricks, Snowflake, BigQuery, MotherDuck), yet current implementations remain extremely expensive and inefficient.
         - We need to make AI-SQL orders of magnitude faster (as my lab is studying with [DocETL](https://docetl.org) and [Quail](https://github.com/fsdatalab/quail)).
       - <span class="tag tag-idea">Solution idea</span> Orgs and agents will increasingly assemble custom high-throughput stacks as databases split into separate parts that orgs can mix and match—such as pairing SlateDB (storage) with DataFusion (query engine), agent skills, and custom UIs—though we still need to figure out how to autonomously maintain custom stacks.
  2. **Trace analytics:** Trace analytics treats trace-shaped data (records of an agent's reasoning steps, tool calls, queries, and human interactions) as a first-class data source to query alongside tables and documents.
     - People today talk about trace analytics mostly as a way to debug failures or teach agents to improve from past runs.
     - Trace data is much bigger than agent self-improvement: agents write all the code and run all the queries over data (as well as day-to-day work), so all business logic and reasoning about the business end up encoded in traces.
     - Agents become the most knowledgeable knowledge workers in any org, making traces the primary record of business knowledge (more than Slack or internal docs).
     - <span class="tag tag-example">Example</span> Orgs and agents can query traces directly for business questions, e.g.,
       - _Increasing sales for a cohort:_ query traces to read the reasoning and experiments agents already ran on similar users.
       - _Drafting an investor update:_ query traces to see what changed in revenue last quarter and why.
       - _Pitching a new customer:_ query traces from similar accounts to read the reasoning behind what worked and what failed.
     - How can humans and agents query massive trace logs at scale?
       - <span class="tag tag-idea">Solution idea</span> Build trace analytics on top of SQL + AI functions, akin to how Looker sits on top of data warehouses like Snowflake and BigQuery. Trace analytics introduces custom query patterns, such as comparing across historical runs for a task or comparing across parallel attempts at one task. We will have to figure out the new query patterns and how to express and execute them well.
       - <span class="tag tag-idea">Solution idea</span> Build dedicated trace-analytics systems from scratch and retrofit database technology under the hood to accelerate queries, akin to how Tableau acquired [HyPer](https://hyper-db.com/). Early systems already exist, including [Docent](https://docs.transluce.org/) by Transluce and [TracePress](https://pypi.org/project/tracepress/) from Laude Institute.
  3. **More efficient reasoning inside the agent:** Speeding up analytics is an AI problem as much as an infrastructure problem—agents burn massive amounts of slow, expensive reasoning tokens just scanning raw data for what matters.
     - **How can agents spot patterns cheaply before burning expensive reasoning tokens?**
       - <span class="tag tag-idea">Solution idea</span> We need to design "the agent's chart"—compact data representations letting an agent spot anomalies during a fast prefill pass (reading input with no reasoning tokens) before spending slow reasoning tokens.
         - Visual charts played the exact same role for humans before AI, making anomaly spotting fast before slow reasoning began.
       - <span class="tag tag-idea">Solution idea</span> Another approach is to develop specialized agents (mirroring how human data teams specialize into roles) instead of running a slow generalist reasoning loop on every step.
         - Decision models, such as TypeSafe's [Jev](https://typesafe.ai), could be a new primitive here.
  4. **Runtimes for swarms:** Exploring hypotheses effectively requires running large agent swarms efficiently, i.e., without wasting GPU and CPU cycles.
     - **How can runtimes execute agent swarms efficiently?**
       - <span class="tag tag-idea">Solution idea</span> We need to build dedicated swarm runtimes to predict resource demand and co-schedule execution (e.g., sharing KV caches and sandboxes) so neither GPUs (inference) nor CPUs (tool calls) sit idle.


  - **Building the new stack with AI agents:** Orgs will likely rely heavily on AI agents to build and optimize the infrastructure above, accelerating development far beyond the pace of past software eras.
  - Related: see this Berkeley vision (led by my PhD advisor Aditya Parameswaran) for other interesting ideas of how agents will change data systems.<sup><a href="#note-30">30</a></sup>

#### Governance for Autonomous Agent Teams

- **What is new about governance in Shift 2?** In Shift 1, each agent worked for one person, so the agent could borrow that person's permissions. In Shift 2, one agent team works for many people at once. The agents also read unstructured files and take actions in the world.
  1. **Governing reads:** Two things change for read permissions in Shift 2:
     - Autonomous agent teams act across multiple people holding different roles, so one human's RBAC or OBO role no longer fits.
       - <span class="tag tag-idea">Solution idea</span> We need to develop mechanisms for granting short-lived permissions scoped to a single task—a "task-based access control," if you will—instead of tying access to one human role or RBAC.
     - Agents also read unstructured files (such as S3 docs or sales calls), where useful product feedback often sits alongside PII or confidential terms.
       - <span class="tag tag-idea">Solution idea</span> We need to develop automated filters to strip PII and confidential terms from unstructured files before an agent reads them.
       - <span class="tag tag-idea">Solution idea</span> An alternative, much easier solution is to skip the filters. Orgs strip PII because human analysts see the data. If agents do all of the analysis and the model provider stores nothing (ZDR, or zero data retention), no human ever sees the PII. However, agents would then have permissions humans don't, which might make some orgs uncomfortable.
  2. **Governing writes (actions in the world):** Human or LLM approval on every action slows orgs down (echoing Benn Stancil's _Go crazy, folks, go crazy_), yet unchecked agents risk legal or financial harm.<sup><a href="#note-31">31</a></sup>
     - **How can orgs govern agent actions without slowing down?**
       - <span class="tag tag-idea">Solution idea</span> We need to develop new frameworks for matching oversight to an action's reversibility and worst-case impact (users or dollars affected); e.g., a "risk-based" permissioning system.
       - <span class="tag tag-example">Example</span> Launching a low-budget GTM ad is a low-stakes action and should ship automatically after fast legal and brand checks; changing enterprise pricing is high-stakes and should require human sign-off.
  3. **Governing after the fact (auditability):** Mistakes will still slip through read and write controls.
     - **How can orgs investigate mistakes after the fact?**
       - <span class="tag tag-idea">Solution idea</span> We need to develop reliable audit logs built on agent traces to record every file an agent team read and every action the agents took.

## Shift 3: Agents Direct

### The Lead-Up & The Shift

- **What triggers Shift 3?** Shift 2 agent teams run and learn from parallel experiments faster than humans can think up fresh hypotheses, so human attention becomes the bottleneck once again if people must pick every question up front.
- **The Shift:** Humans move all the way left to setting high-level objectives and taste (such as brand guidelines), while agents continuously manage and monitor data to surface new questions and propose experiments themselves.
- **What the ecosystem looks like:** In Shift 3, humans and agents constantly interact with each other and with deterministic software (e.g., databases and APIs). Agents sit at almost every boundary: between a human and deterministic software, between a human and another agent, between two humans, and between two agents.
  - Shift 3 opens up new frontier directions, from ML and data systems to how we design human work itself. The next sections cover them one by one.
  - The Shift 3 sections are intentionally less developed than the earlier ones, because Shift 3 is further away and harder to predict.

#### Co-Optimizing the Model, the Harness, and the Data System

- **Why co-optimize?** We will probably improve each layer of the analytics stack separately in Shift 2. The three layers are the model, the harness, and the data system (warehouses and query engines).
  - When optimizing one layer in Shift 2, we will probably assume the other two layers stay static.
  - One layer may deliver the biggest gains in Shift 2 and appear to "win," but optimizing each layer in isolation will probably not be the best idea.
  - We still lack a good sense of what each layer should own, so co-optimizing (i.e., jointly designing and improving) all three layers will offer the bigger opportunity in Shift 3.
- **One hypothesis for how the three layers could work together:**
  - The model will learn, in post-training, to use data systems efficiently, including sharing intent early so the data system can plan better.
  - The harness will keep the context layer accurate and consistent. It will also expose cost utilities (i.e., tools reporting what a query will cost) and let the model steer or revise intent given to the data system.
  - The data system will use early knowledge of agent intent to plan and process data across entire sessions, and will adapt when the agent changes course mid-query.
- **Training will be expensive:** Co-optimizing requires realistic RL (reinforcement learning) environments with the harness and data system in the loop, and building realistic enterprise RL tasks by hand reportedly costs thousands of dollars, and up to $1M, apiece.

#### A New "Intent Layer"

- **What happens when agents direct the questions?** Humans kept high-level goals and team trade-offs in their heads through Shift 2. Unwritten intent breaks down once agents act fully autonomously across an org.
- **Why specifying intent matters:** Differentiated ideas will come from humans, not agents (see more in "Cultivating Original Ideas" below).
- **Why following intent will be hard for agents:** Human instructions are fundamentally underspecified, because humans can't write down their preferences on everything.
  - Humans often don't know what they want until they see it, even if they could write down every preference.
  - Agents must therefore reason on the fly about which questions to pursue and which actions to take.
  - Agents will inevitably show some “emergent” misalignment (unintended behavior following literal instructions while breaking unstated expectations) when they assume things a human didn't provide input on.
    - <span class="tag tag-example">Example</span> A growth agent chasing a signup goal, for example, might offer six-month free trials or email active users daily (which is annoying) because no rule explicitly forbade either strategy.
- **Open problems for the intent layer:**
  1. **Capturing intent**
     - Humans will prefer to state goals and taste in natural language and change them often, even daily.
     - However, agents need intent precise enough to act on (e.g., in a formal spec).
     - <span class="tag tag-idea">Solution idea</span> One idea is an LLM-based translation layer: humans state intent in natural language, and the layer asks clarifying questions to firm it up into a spec (h/t Bryan Bischof).
  2. **Reconciling intent across people and teams**
     - Consensus becomes the bottleneck once again, but now over goals rather than metric definitions or conclusions.
     - Different teams hold competing priorities (such as Growth pushing for signups while Finance protects margin), and even one person can state a new goal contradicting an older one.
     - Orgs will need ways to find conflicts before agents act on them and to send the trade-offs back to the people who own them.
  3. **Checking agent actions against intent**
     - Shift 2 governance checks whether an agent _may_ take an action.
     - The intent layer must also check, at a higher level, whether an allowed action _serves what the org wants_.
     - Some intent is easy to check (for example, "do not mention competitors by name"), while other intent needs interpretation (for example, "technical tone, no clickbait").
     - Orgs will therefore need automated checks aligned with human judgment.
  4. **Evolving intent over time**
     - Intent cannot stay static, because of emergent misalignment and _criteria drift_ (humans revising old preferences after seeing concrete agent decisions or changes in the world).<sup><a href="#note-32">32</a></sup>
     - Humans refine intent after seeing concrete examples, yet the examples sit buried in production traces humans will probably not read.
     - Orgs will need ways to surface the examples most likely to make humans refine intent.

#### Cultivating Original Ideas

- **Why do original human ideas matter?** Competing orgs with agents will optimize the same funnels and converge on the same average strategy. Real business differentiation comes from expanding the space of questions and bets an org even thinks to pursue.
  - Pure execution skill matters less for us as individuals once agents can build almost anything.
  - What sets us apart are our human stories and motivations, bringing outside context and caring deeply enough to push a non-obvious direction.
- **Where will original human ideas come from?** Humans who spend all day chatting with AI agents (or engaging with AI agents on social media) will stop generating fresh, out-of-distribution ideas—collapsing human thinking onto the same distribution as the models. Orgs will need to cultivate diverse, original human ideas to complement what agents propose.
  - It might turn out that craft will matter for developing taste: people may only learn what "good looks like" by working with data by hand. If humans stop working with data directly, taste will likely change.
  - Orgs will need to actively encourage offline, AI-free experiences: reading books, traveling, meeting new people, and deep thinking without an AI.
  - Radical new work cadences are not far-fetched—such as mini-sabbaticals or "six months on, six months off" rotations, where returning employees bring fresh perspectives and regroup with different teammates each cycle.
  - Freer movement of people across academia and different industries—not just inside one org—gives orgs a steady supply of outside context.

## Conclusion: Now Is a Fantastic Time to Build

- **More shifts will come:** Shift 3 will likely not be the last left shift, but thinking further ahead is too hard for now. Even for the three shifts above, the tactical questions of how to define them more concretely and build them are wide open.
- **AI is resetting the field; not ending it:** Designing around human attention built a massive data analytics industry over the last few decades, and shifting human attention further left opens a far bigger chapter ahead.
- **Foundational abstractions are still waiting to be invented:** Every left shift creates wide-open problems across databases, systems, security, AI/ML, HCI, programming languages, and formal methods where the winning abstractions do not exist yet.
- **Now is a fantastic time to build:** Researchers and builders in industry and academia have a rare opportunity to rethink how data analytics works from the ground up. We have a chance to make history, and the people who work today will shape data analytics for the decades to come.


## Acknowledgements

A huge, HUGE thank you to Hamilton Ulmer, Bryan Bischof, and Hamel Husain for deeply engaging on drafts and inspiring new intellectual debates.

An additional thank you goes to the many other brilliant human beings I've had the privilege of interacting with over the last year, across academia (via defending my PhD thesis and interviewing on the computer science faculty job market in the US) and industry (via teaching the AI Evals Course to ~5k AI engineers and PMs, and more recently, working in the "data business" for agent post-training).

These views are mine and not any of my past, current, or future employers'.

## Notes

<span id="note-1"><strong>1.</strong></span> Gartner, [Market Share Analysis: Database Management Systems, Worldwide, 2025](https://www.gartner.com/en/documents/7858381) (May 2026), as reported by [Virtualization Review](https://virtualizationreview.com/articles/2026/11/16/gartner-cloud-gains-share-but-on-prem-database-spending-keeps-growing.aspx): the database management systems market grew 17.9% to $140.2 billion in 2025.

<span id="note-2"><strong>2.</strong></span> Snowflake reports a 72% product gross margin for [the 2026 fiscal year](https://investors.snowflake.com/news/news-details/2026/Snowflake-Reports-Financial-Results-for-the-Fourth-Quarter-and-Full-Year-of-Fiscal-2026/default.aspx), and MongoDB reports a 73% gross margin for the [fourth quarter of the 2026 fiscal year](https://investors.mongodb.com/news-releases/news-release-details/mongodb-inc-announces-fourth-quarter-fiscal-2026-financial).

<span id="note-3"><strong>3.</strong></span> Amy X. Zhang, Michael Muller, and Dakuo Wang. [How do Data Science Workers Collaborate? Roles, Workflows, and Tools](https://doi.org/10.1145/3392826). *Proceedings of the ACM on Human-Computer Interaction* 4, CSCW1, 2020.

<span id="note-4"><strong>4.</strong></span> Shreya Shankar, Rolando Garcia, Joseph M. Hellerstein, and Aditya G. Parameswaran. [“We Have No Idea How Models will Behave in Production until Production”: How Engineers Operationalize Machine Learning](https://doi.org/10.1145/3653697). *Proceedings of the ACM on Human-Computer Interaction* 8, CSCW1, 2024.

<span id="note-5"><strong>5.</strong></span> Sean Kandel, Andreas Paepcke, Joseph M. Hellerstein, and Jeffrey Heer. [Enterprise Data Analysis and Visualization: An Interview Study](https://doi.org/10.1109/TVCG.2012.219). *IEEE Transactions on Visualization and Computer Graphics* 18, 12 (VAST 2012).

<span id="note-6"><strong>6.</strong></span> As an aside, software faces the same question now that anyone can prompt an agent to build an app.

<span id="note-7"><strong>7.</strong></span> Katie Bauer. [The life and times of data teams in the AI era](https://hex.tech/blog/data-teams-in-ai-era/). Hex, July 17, 2026.

<span id="note-8"><strong>8.</strong></span> Tristan Handy. [Five things I believe about the future of analytics](https://roundup.getdbt.com/p/five-things-i-believe-about-the-future). *The Analytics Engineering Roundup* (dbt Labs), April 19, 2026. The post predicts that agents will be the primary consumers of analytic data within 12 months.

<span id="note-9"><strong>9.</strong></span> Josh Cherry, Clement Peng, Johanne Jiao, Justin Leder, and Chen Chang. [How Anthropic enables self-service data analytics with Claude](https://claude.com/resources/articles/how-anthropic-enables-self-service-data-analytics-with-claude). Anthropic, June 3, 2026.

<span id="note-10"><strong>10.</strong></span> Fivetran. [The enterprise data infrastructure benchmark report 2026](https://www.fivetran.com/blog/the-enterprise-data-infrastructure-benchmark-report-2026). Fivetran, March 26, 2026. The report surveys 500 senior data and technology leaders.

<span id="note-11"><strong>11.</strong></span> Fivetran. [Fivetran launches 2026 Agentic AI Readiness Index](https://www.fivetran.com/press/fivetran-launches-2026-agentic-ai-readiness-index-revealing-gap-between-enterprise-investment-and-data-preparedness-for-agentic-ai). Fivetran, May 5, 2026. The index uses a Redpoint Ventures survey of 400 data professionals.

<span id="note-12"><strong>12.</strong></span> MotherDuck. [Context belongs in the warehouse](https://motherduck.com/blog/context-belongs-in-the-warehouse/). MotherDuck blog, 2026.

<span id="note-13"><strong>13.</strong></span> Ian Macomber. [The Shape and Feel of the Post-AI Data Stack](https://www.iandmacomber.com/blog/post-ai-data-stack/). August 30, 2026.

<span id="note-14"><strong>14.</strong></span> Reilly Wood. [Designing MCP tools for agents: Lessons from building Datadog's MCP server](https://www.datadoghq.com/blog/engineering/mcp-server-agent-tools/). Datadog, March 4, 2026.

<span id="note-15"><strong>15.</strong></span> MotherDuck. [MotherDuck as an AI Agent Data Layer: How to Power LLM Workflows with DuckDB and the MCP Server](https://motherduck.com/learn/motherduck-ai-agent-data-layer/).

<span id="note-16"><strong>16.</strong></span> Katherine Harrison. [Introducing the Knowledge Engine](https://hex.tech/blog/knowledge-engine/). Hex, November 19, 2026.

<span id="note-17"><strong>17.</strong></span> Harrison Chase. [How to build a knowledge factory](https://www.langchain.com/blog/knowledge-factory). LangChain, November 21, 2026.

<span id="note-18"><strong>18.</strong></span> Bonnie Xu, Aravind Suresh, and Emma Tang. [Inside OpenAI's in-house data agent](https://openai.com/index/inside-our-in-house-data-agent/). OpenAI, January 29, 2026.

<span id="note-19"><strong>19.</strong></span> Kirsten Lum. [Post on X about semantic layers](https://x.com/kirsten_lum_/status/2125614045118255211). November 25, 2026.

<span id="note-20"><strong>20.</strong></span> Snowflake. [Mining Query History to Build Better Semantic Models for AI](https://www.snowflake.com/en/engineering-blog/mining-query-history-to-build-better-semantic-models-for-ai/). Snowflake Engineering Blog, April 23, 2026.

<span id="note-21"><strong>21.</strong></span> Mark Chen et al. [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374). arXiv:2107.03374, OpenAI, 2021. The paper popularized pass@k.

<span id="note-22"><strong>22.</strong></span> Andrew Lee. [Introducing Evals](https://hex.tech/blog/evals/). Hex, August 4, 2026.

<span id="note-23"><strong>23.</strong></span> Ananth Packkildurai. [The Self-Organizing Data Stack](https://www.dataengineeringweekly.com/p/the-self-organizing-data-stack). *Data Engineering Weekly*, October 14, 2026.

<span id="note-24"><strong>24.</strong></span> Databricks and Snowflake both document how agents can work with the permissions of the person who asked. See Databricks' [Authentication for agents](https://docs.databricks.com/aws/en/agents/custom-agents/agent-authentication) and Snowflake's [Horizon Context](https://docs.snowflake.com/en/user-guide/snowflake-horizon/horizon-context).

<span id="note-25"><strong>25.</strong></span> Kirsten Lum. [Post on X about BYOP](https://x.com/kirsten_lum_/status/2124364530700714113). November 2026. Here's a nice post from Kirsten Lum arguing for letting the cloud provider's IAM set permissions on the ontology automatically.

<span id="note-26"><strong>26.</strong></span> Vasiya Krishnan and Jiaxun Wu. [Conversational analytics in BigQuery brings trusted agentic reasoning to everyone](https://cloud.google.com/blog/products/data-analytics/conversational-analytics-in-bigquery-now-ga). Google Cloud, June 30, 2026.

<span id="note-27"><strong>27.</strong></span> Jordan Tigani. [Duck, Dive, and Answer](https://motherduck.com/blog/duck-dive-and-answer/). MotherDuck blog, February 19, 2026.

<span id="note-28"><strong>28.</strong></span> Eric Glyman. [Introducing Glass: Learn things once](https://ramp.com/blog/introducing-glass). Ramp, October 13, 2026.

<span id="note-29"><strong>29.</strong></span> Samir Passi and Steven J. Jackson. [Trust in Data Science: Collaboration, Translation, and Accountability in Corporate Data Science Projects](https://arxiv.org/abs/2002.03389). Proc. ACM Hum.-Comput. Interact. 2, CSCW, Article 136, November 2018.

<span id="note-30"><strong>30.</strong></span> Aditya G. Parameswaran, Shubham Agarwal, Kerem Akillioglu, Shreya Shankar, Sepanta Zeighami, Rishabh Iyer, Matei Zaharia, Alvin Cheung, Natacha Crooks, Joseph Gonzalez, Joseph Hellerstein, and Ion Stoica. [Intelligence is Free, Now What? Data Systems for, of, and by Agents](https://bair.berkeley.edu/blog/2026/07/07/intelligence-is-free-now-what/). BAIR Blog, July 7, 2026.

<span id="note-31"><strong>31.</strong></span> Benn Stancil. [Go crazy, folks, go crazy](https://benn.substack.com/p/go-crazy-folks-go-crazy). February 13, 2026. The post argues that _“the right way and winning way aren’t necessarily the same thing.”_

<span id="note-32"><strong>32.</strong></span> Shreya Shankar, J.D. Zamfirescu-Pereira, Björn Hartmann, Aditya G. Parameswaran, and Ian Arawjo. [Who Validates the Validators? Aligning LLM-Assisted Evaluation of LLM Outputs with Human Preferences](https://doi.org/10.1145/3654777.3676450). In *UIST 2024*.
