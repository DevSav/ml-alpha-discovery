# Repository coding instructions

- Keep code very simple and easy to read. Use direct, explicit steps and familiar Python before adding abstractions or clever pandas expressions.
- Comment each meaningful processing stage. Explain why the step exists and call out assumptions that affect dates, labels, information availability, or portfolio results.
- Give each module and public function a short docstring describing its purpose and inputs or outputs.
- Keep comments accurate when code changes. Avoid comments that only restate the next line.
- Prefer small functions with one clear responsibility. Do not add frameworks or dependencies without a concrete need in the research plan.
- Make time alignment explicit. Clearly distinguish signal dates, feature lookback windows, target end dates, and execution dates.
- Keep prototype assumptions visible in configuration and documentation; do not imply that the 20-stock universe supports unbiased historical conclusions.
