# Security event review

The saved prices contain bank-failure halts with missing sessions and sometimes
positive volume at a stale close. Volume alone is therefore not a sufficient
tradability check. The explicit intervals below override even positive-volume
rows during a documented halt. Original raw data and training labels are unchanged.

| Dataset symbol | First halted session | First OTC session | Saved first OTC adjusted close |
| --- | --- | --- | --- |
| SBNY | 2023-03-13 | 2023-03-28 | 0.1300 |
| SIVB | 2023-03-10 | 2023-03-28 | 0.4000 |
| FRC | 2023-05-01 | 2023-05-03 | 0.3336 |

Sources for the dates:

- Signature: [Nasdaq halt notice](https://www.nasdaq.com/press-release/nasdaq-halts-signature-bank-2023-03-13)
  and [Bloomberg's March 28 trading-resumption report](https://news.bloomberglaw.com/capital-markets/svb-signature-trading-resumption-is-lifeline-for-options-owners).
- SVB: [Nasdaq halt notice](https://ir.nasdaq.com/news-releases/news-release-details/nasdaq-halts-svb-financial-group)
  and [OCC memo 52179](https://infomemo.theocc.com/infomemos?number=52179),
  identifying SIVBQ as the OTC continuation effective March 28.
- First Republic: [Bloomberg index notice](https://assets.bbhub.io/professional/sites/10/Annoucement-First-Republic-Receivership.pdf)
  identifies the halt before the May 1 open;
  [OCC memo 52352](https://infomemo.theocc.com/infomemos?number=52352)
  identifies FRCB as the OTC continuation effective May 3.

The prices in the table are observations from the local pinned dataset, not
independently verified execution quotes. We assume access to OTC trading and
execution at its recorded close, including short covering. This is a retrospective
simulation policy, not evidence that these fills or stock loans were available.
The first OTC price is not a final receivership cash recovery.

The simulation retains the previous mark during each halt, then recognizes the
entire recorded price change on reopening. It never writes the future OTC price
into earlier dates. The policy delays loss recognition and understates risk during
the halt. It excludes new positions only from the event's start date, with no
advance removal from the universe, and exits existing holdings on reopening.

This review covers these three events only. Local zero-volume rows also exist
for SW on 2023-04-13 and 2023-09-28; their cause and historical issuer mapping
have not been verified. They receive no override. Any strategy encountering
them stops with a specific diagnostic. Other gaps and corporate actions remain
subject to the audit limitations. Model labels still use observed-row horizons;
this portfolio correction does not repair labels or rerun the trained models.
