---
title: "Why doesn't giving my data agent our past SQL queries make it more accurate?"
section: database-systems
order: 34
description: "Raw query history is too noisy for the agent to learn from. Anthropic's analytics agent answered 21% of questions correctly on its own, and raw access to thousands of prior queries changed accuracy by less than 1%. Accuracy rose to over 95% once the team distilled the queries into structured reference docs for each domain. Snowflake's Semantic View Autopilot takes the same approach, turning query history into metric definitions for people to review."
sources:
  - title: "What Happens to Data Analytics After AGI?"
    url: https://fsdatalab.github.io/blog/analytics-after-agi/
  - title: "How Anthropic enables self-service data analytics with Claude"
    url: https://claude.com/resources/articles/how-anthropic-enables-self-service-data-analytics-with-claude
  - title: "Mining Query History to Build Better Semantic Models for AI (Snowflake)"
    url: https://www.snowflake.com/en/engineering-blog/mining-query-history-to-build-better-semantic-models-for-ai/
---
