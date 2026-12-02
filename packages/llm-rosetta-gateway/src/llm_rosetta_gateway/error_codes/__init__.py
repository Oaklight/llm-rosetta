"""One home for every gateway error code and the class it belongs to.

A request that fails upstream is answered in four places — the transport
formats a terminal event, the middleware builds the JSON envelope, the proxy
decides whether to retry or fail over, and the admin reads what was logged —
and each of them used to carry its own set literal, regex or wording table.
This package owns the answer for all of them:

* :mod:`error_codes.classes` — the action class of an HTTP status: what the
  route should do about it, with every deliberate exclusion and its reason.
* :mod:`error_codes.catalogue` — measured data: a body spelling or a vendor's
  error code mapped to a class, with the capture date and raw body it was
  measured from.
* :mod:`error_codes.envelopes` — the client-facing JSON envelope per dialect
  and the terminal wording the stream and the JSON leg must agree on.
* :mod:`error_codes.matching` — every rule that reads an error *body*:
  soft-error patterns, code extraction, 401 session markers, and the
  gateway-side tool hints appended to a rejection.

The package sits in the foundation layer: the transport, middleware, proxy and
app all read it, and it imports no other gateway package.  The *decision* a
class leads to (demote, fail over, retry, return) stays in ``proxy/`` — it
depends on quota, routing and the request's budget, which this layer cannot
see.  The proxy asks this package what a status or a body is, and decides.

A class names what is at fault, not whose fault it is to word: ``envelopes``
keeps the per-dialect wording, because a 500 can be transient for routing and
still be the gateway's own fault to report.
"""
