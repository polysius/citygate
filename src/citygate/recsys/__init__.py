"""Energy-efficiency offers: a two-stage recommender, and the gas demand its enrolments remove.

Ported from two-stage-recsys (Rust). Left out on purpose: the two-tower model (ALS and item
co-occurrence already cover the embedding and neighbourhood retrievers on a 250-offer catalogue), the
Redis cache and the axum server (this twin has no online serving path; the node graph runs the model
in batch and the plan year is the horizon).
"""
