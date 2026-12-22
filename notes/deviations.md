# Deviations from the pre-registration

1. **AutoARIMA replaced by AutoCES.** With season 24, statsforecast's AutoARIMA took about 20 s per series on this
   machine (about 4 h for the hourly items); AutoCES takes 0.3 s. Decided during the smoke tests, before any full
   run.
2. **Classical context.** Classical models are fitted on the last 1024 points (stated in the pre-registration).
