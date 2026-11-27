# gene_sequencing

### 1\. Sequence Differentiation:

Goal: Differentiate two DNA sequences (s1 and s2) to a minimal combined length.

Method:

Assign numerical values to DNA bases:

T: 1

A: -2

G: 3

C: -4

Subtract the corresponding values for each base position between s1 and s2.

### 2\. Subsequence Matching:

Goal: Identify potential matching subsequences between the differentiated sequences.

Method:

Compare the differentiated sequences.

If a section in both sequences has the same value, it might be a matching subsequence.

However, verify the actual base sequence for confirmation (e.g., s1\[4:10\] and s2\[0:6\] might have the same differentiated value but not be identical base sequences).

### 3\. Finding All Potential Subsequences:

Goal: Identify all possible matching subsequences of any length (from 1 to n).

Method:

Iterate through all possible starting positions in both sequences.

Store potential subsequences as tuples containing:

(x, y, diff)

x: Start position on s1

y: Start position on s2

diff: Difference value (length of the subsequence + 1)

Append these tuples to a dictionary.

Sort the dictionary in descending order of subsequence length (diff).

### 4\. Building the Alignment (Work in Progress):

Goal: Combine the identified subsequences into a final alignment while considering compatibility with all other subsequences.

(Details of this step are not provided in the code snippet)

### 5\. Scoring (Work in Progress):

Goal: Assign a score to the final alignment based on its quality, potentially considering factors like:

Number of matching bases

Number of mismatches or gaps

Length of the alignment

Note: This explanation is based on the code comments and might require further clarification for the specific application.







## Correctness

The recursive sum/difference encoding $E_k(x) = (S^k x, D^k x)$, where $(Sx)_i = x_i + x_{i+1}$ and $(Dx)_i = x_i - x_{i+1}$, is **collision-free for depth $k \le \lfloor n/2 \rfloor$** on sequences of length $n$, under exact (unbounded integer) arithmetic and any injective base-to-integer mapping. So a genome window of length $n$ whose encoding equals a query's encoding at a safe depth is guaranteed to be the query itself. For $k > \lfloor n/2 \rfloor$ the map is not injective over the integers. The guarantee needs **both** the sum and difference vectors, compared in full; differences alone are not injective for any $k \ge 1$.

Caveats:

- **Overflow:** entries grow roughly like $4 \cdot 2^k$. Fixed-width types (e.g. NumPy `int64`) can overflow past about depth 60, and floats lose exactness past about depth 50. Use Python `int` or another exact type.
- **Alphabet:** over $\{A,C,G,T\}$ only, collisions can first appear deeper than $\lfloor n/2 \rfloor$. The bound is a safe depth, not the exact DNA threshold.
- **Splicing:** mature transcripts are spliced, so a whole transcript usually isn't a contiguous genomic window. Match exons or pre-mRNA instead.

Full proof: [PROOF.md](PROOF.md). Numerical checks: [verify_encoding.py](verify_encoding.py) (`python3 verify_encoding.py`).
