---
title: "How should an AI agent get permission to query our data warehouse?"
section: database-systems
order: 36
description: "Let the agent act as the person who asked, through On-Behalf-Of (OBO) authorization, instead of a shared admin account that bypasses your access rules. The warehouse's existing row- and column-level permissions and your cloud IAM then decide what the agent sees, exactly as for that person. BigQuery, Databricks, and Snowflake all support this. Autonomous agent teams that work for many people need something new, such as short-lived permissions scoped to one task."
sources:
  - title: "What Happens to Data Analytics After AGI?"
    url: https://fsdatalab.github.io/blog/analytics-after-agi/
  - title: "Authentication for agents (Databricks)"
    url: https://docs.databricks.com/aws/en/agents/custom-agents/agent-authentication
  - title: "Horizon Context (Snowflake)"
    url: https://docs.snowflake.com/en/user-guide/snowflake-horizon/horizon-context
asked:
  - https://community.databricks.com/t5/generative-ai/rls-in-genie-space/td-p/135198
  - https://community.databricks.com/t5/generative-ai/using-genie-conversational-api-with-external-users-and-data/td-p/134463
---
