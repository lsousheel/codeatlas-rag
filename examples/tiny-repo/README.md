# Tiny library service

A synthetic repository for CodeAtlas tests. No personal code or credentials.

Requests pass through `authenticate`, then the request limiter, then the cache.
The cache expires entries after 30 seconds. Authentication tokens shown here are
test placeholders only. This example is intentionally not a production service.

To test the public import UI, copy this directory into a new public GitHub repo,
commit it, push it, and import that repository URL. Offline tests use these same
concepts without network access. Do not execute imported code inside CodeAtlas.
