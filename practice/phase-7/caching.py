r"""Build an exact-match cache and a semantic cache in front of a mock LLM call, then measure the hit rate.

Practice for: ../../docs/phase-7/01-optimization-and-caching.md  (7.2 — Optimization & Caching)
Read that doc's Practice Activity section, then implement below.

TASK
----
Write a `mock_llm(prompt)` that just sleeps briefly and returns a canned string. Wrap it in two caches: an exact-match cache (a dict keyed by the normalized prompt) and a semantic cache that embeds each query and returns a stored answer when cosine similarity to a past query exceeds a threshold (e.g. 0.9). Feed in a list mixing near-duplicate queries ("How do I get a refund?" / "What's your refund policy?") and unrelated ones, then print the hit rate for each cache.

DONE WHEN
---------
Near-duplicate queries score a semantic-cache hit, unrelated queries miss, and the printed hit rate matches what you'd expect by hand. Hint: a cheap offline embedding is a bag-of-words or character-trigram vector — no external model needed; cosine = dot product over the product of norms.

STRETCH (optional)
------------------
Sweep the similarity threshold from 0.7 to 0.95 and chart how hit rate trades off against serving a wrong cached answer.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
