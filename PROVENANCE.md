# Provenance

- The matrix was found on 22 December 2026 (11:58 UTC) and verified the same day (12:04 UTC).
- This is AI-assisted work: the search design, both programs and the checks were produced with AI coding agents
  (Claude Code) directed by the repository owner. The verifier was written by a separate agent from the mathematical
  specification, without access to the search program.
- No novelty or priority claim is made. On 22 December 2026 the tracker at
  https://yair-lavi.com/mincs-list/conjecture-36/ listed n = 49 as the first open order; a search of
  OpenProblemsInNLA (problem AC-11), arXiv and the web that day found no attaining matrix of order 49 or higher.
  The matrices of orders 36 to 48 reported on that tracker were not available to us and were not used.
- The idea of bordering a matrix and solving for the last row by meet in the middle is the one used in Colbrook's
  submission for orders up to 35; the changes here are the doubled rows (which make the cofactors computable at
  order 48) and the nearly orthogonal core (which makes them small).
- Hardware: 4 cores of an x86-64 server CPU with AVX-512; g++ 13.3; Python 3 with numpy for the tools.
