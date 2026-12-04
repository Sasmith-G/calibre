"""Market data model, CSV I/O and the ground-truth market simulator.

Strict boundary: :mod:`calibre.market.data` is everything the valuation engine
may see. Simulator ground truth (:class:`~calibre.market.simulator.MarketTruth`)
is only ever consumed by :mod:`calibre.evaluation`.
"""
