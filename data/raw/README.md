# Raw Dataset Provenance & Extraction Protocol

- **Source:** Apple Podcasts / iTunes Reviews Dataset (`thoughtvector/podcastreviews`, Kaggle)
- **Raw Archive Volume:** 5,607,021 user reviews across 3,256,501 listeners, 2,077,665 podcasts, and 110 categories (`raw_stats.json`).
- **Filtering & Cleaning Pipeline:**
  1. Dropped records with null `user_id`, `podcast_id`, or `rating`.
  2. Deduplicated repeated user-podcast reviews keeping the latest timestamp (`5,375,091` remaining).
  3. Removed extreme bot/spam accounts exceeding `135` reviews (`5,333,474` remaining).
  4. Applied iterative $k$-core filtering (`min_user_reviews = 8`, `min_podcast_reviews = 15`), producing `249,597` clean interactions across `18,088` active users and `4,954` podcasts (`data/cleaned/`).
