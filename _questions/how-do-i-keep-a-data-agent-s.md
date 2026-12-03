---
title: "How do I keep a data agent's context up to date as schemas and definitions change?"
section: database-systems
order: 35
description: "Run a background curator agent instead of editing context files by hand. Without maintenance, Anthropic's agent fell from 95% to 65% accuracy in one month. Hex's Knowledge Engine runs a nightly curator over past threads and rates each fact from Verified to Debunked, and OpenAI's data agent rebuilds its context daily from table usage and past queries. Curators work best when they fill in structured fields, drawing on query logs, PR diffs, traces, and docs."
sources:
  - title: "What Happens to Data Analytics After AGI?"
    url: https://fsdatalab.github.io/blog/analytics-after-agi/
  - title: "Introducing the Knowledge Engine (Hex)"
    url: https://hex.tech/blog/knowledge-engine/
  - title: "Inside OpenAI's in-house data agent"
    url: https://openai.com/index/inside-our-in-house-data-agent/
asked:
  - https://community.databricks.com/t5/generative-ai/genie-ontology-is-here-but-who-owns-the-business-definitions/m-p/177418
  - https://community.databricks.com/t5/data-engineering/critical-genie-agents-issue-catalog-rename-causes-tables-and/td-p/164235
---
