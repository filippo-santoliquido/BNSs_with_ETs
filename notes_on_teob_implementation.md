Outstanding issues:

- [ ] the reconstructed polarizations from the individual modes don't 100% agree with the polarizations from TEOB itself, there's some dephasing, probably some wrong sign somewhere.
- [ ] there is some issue with parameter handling within bilby. the waveforms are generated OK, but at some point within the logic of the likelihood they receive NaNs as parameters and things break.

