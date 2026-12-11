# API rate limits
The Acme Cloud REST API allows 100 requests per minute on the Free plan.
The Pro plan allows 1,000 requests per minute and the Business plan allows 5,000 requests per minute.
Enterprise customers can request custom rate limits from their account manager.
When a limit is exceeded, the API returns HTTP 429 with a Retry-After header in seconds.
API keys are created under Settings > Developer > API keys and can be scoped to read-only access.
