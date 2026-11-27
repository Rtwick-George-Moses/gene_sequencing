# Injectivity of the Recursive Sum/Difference Encoding

## 1. Definitions

Fix an injective map from nucleotides to integers (e.g. A=1, C=2, G=3, T=4). A sequence of length $n$ becomes a vector $x = (x_1, \dots, x_n) \in \mathbb{Z}^n$.

For a vector $x$ of length $\ell \ge 1$, define two vectors of length $\ell - 1$:

$$
(Sx)_i = x_i + x_{i+1}, \qquad (Dx)_i = x_i - x_{i+1}, \qquad 1 \le i \le \ell - 1.
$$

The **depth-$k$ encoding** of $x \in \mathbb{Z}^n$ ($0 \le k \le n$) is

$$
E_k(x) = \bigl(S^k x,\; D^k x\bigr) \in \mathbb{Z}^{n-k} \times \mathbb{Z}^{n-k},
$$

where explicitly

$$
(S^k x)_i = \sum_{j=0}^{k} \binom{k}{j} x_{i+j}, \qquad
(D^k x)_i = \sum_{j=0}^{k} (-1)^j \binom{k}{j} x_{i+j}.
$$

All arithmetic is exact (unbounded integers). $S$, $D$, and $E_k$ are linear.

## 2. Main theorem

**Theorem.** For $n \ge 1$ and $0 \le k \le n$:

$$
E_k \text{ is injective on } \mathbb{Z}^n \iff k \le \lfloor n/2 \rfloor.
$$

## 3. Lemmas

**Lemma 1 (difference kernel).** Let $1 \le k \le \ell$ and $x \in \mathbb{Q}^\ell$. If $D^k x = 0$, then there is a polynomial $q$ with $\deg q < k$ such that $x_m = q(m)$ for all $1 \le m \le \ell$.

*Proof.* Induction on $k$.

- $k = 1$: $Dx = 0$ means $x_i = x_{i+1}$ for all $i$, so $x$ is constant (degree $< 1$).
- $k > 1$: $D^k x = D^{k-1}(Dx) = 0$, and $Dx$ has length $\ell - 1 \ge k - 1$. By the induction hypothesis, $(Dx)_i = r(i)$ with $\deg r < k - 1$. Then
  $$x_m = x_1 - \sum_{i=1}^{m-1} r(i).$$
  A sum $\sum_{i=1}^{m-1} r(i)$ of a polynomial of degree $< k-1$ is a polynomial in $m$ of degree $< k$ (Faulhaber's formula). So $x_m = q(m)$ with $\deg q < k$. $\blacksquare$

**Lemma 2 (sign twist).** Let $(\sigma x)_m = (-1)^m x_m$. Then $D \sigma = \sigma S$, and therefore $D^k \sigma = \sigma S^k$.

*Proof.*
$$(D\sigma x)_i = (-1)^i x_i - (-1)^{i+1} x_{i+1} = (-1)^i (x_i + x_{i+1}) = (\sigma S x)_i.$$
The $k$-fold version follows by induction. $\blacksquare$

**Lemma 3 (sum kernel).** Let $1 \le k \le \ell$. If $S^k x = 0$, then $x_m = (-1)^m p(m)$ for some polynomial $p$ with $\deg p < k$.

*Proof.* By Lemma 2, $D^k(\sigma x) = \sigma S^k x = 0$. By Lemma 1, $(\sigma x)_m = p(m)$ with $\deg p < k$, i.e. $x_m = (-1)^m p(m)$. $\blacksquare$

## 4. Proof of the theorem

### (⇐) If $k \le \lfloor n/2 \rfloor$, then $E_k$ is injective.

For $k = 0$, $E_0$ is the identity. Assume $k \ge 1$.

Since $E_k$ is linear, $E_k(x) = E_k(y) \iff E_k(x - y) = 0$. It suffices to show $E_k(z) = 0 \Rightarrow z = 0$.

Suppose $S^k z = 0$ and $D^k z = 0$. Since $k \le n$, Lemmas 1 and 3 give polynomials $p, q$ of degree $< k$ with

$$
q(m) = z_m = (-1)^m p(m) \quad \text{for all } 1 \le m \le n.
$$

- At even $m$: $(q - p)(m) = 0$. There are $\lfloor n/2 \rfloor \ge k$ even values in $\{1, \dots, n\}$, and $\deg(q - p) < k$, so $q = p$.
- At odd $m$: $(q + p)(m) = 0$. There are $\lceil n/2 \rceil \ge k$ odd values, and $\deg(q + p) < k$, so $q = -p$.

Hence $p = q = 0$, so $z = 0$. $\blacksquare$

### (⇒) If $k > \lfloor n/2 \rfloor$, then $E_k$ is not injective on $\mathbb{Z}^n$.

If $k \ge \lfloor n/2 \rfloor + 1$, then since $2\lfloor n/2 \rfloor \ge n - 1$,

$$
\dim(\text{output}) = 2(n - k) \le 2n - 2\lfloor n/2 \rfloor - 2 \le n - 1 < n.
$$

A linear map $\mathbb{Q}^n \to \mathbb{Q}^{2(n-k)}$ with $2(n-k) < n$ has a nonzero kernel vector. Clearing denominators gives a nonzero $v \in \mathbb{Z}^n$ with $E_k(v) = 0$, so $E_k(x) = E_k(x + v)$ for every $x$. $\blacksquare$

## 5. Application: genome vs. transcript

To search a genome $G$ for a transcript $T$ with $|T| = n$, slide a window of length $n$ along $G$ and compare $E_k(\text{window})$ to $E_k(T)$.

**Corollary.** If $k \le \lfloor |T|/2 \rfloor$, then $E_k(\text{window}) = E_k(T)$ implies window $= T$. There are no false matches, regardless of $|G|$, the sequence content, or the choice of integer encoding.

The genome length affects only the number of windows checked, not the depth bound.

## 6. Scope and caveats

1. **Exact arithmetic is required.** Entries of $S^k x$ grow up to about $\max|x_i| \cdot 2^k$. With 64-bit signed integers and values in $\{1,2,3,4\}$, overflow occurs beyond $k \approx 60$; with IEEE doubles, exactness is lost beyond $k \approx 50$. Overflow can introduce collisions not covered by this proof.
2. **Finite alphabets.** The (⇐) direction holds for any alphabet. The (⇒) direction is over all of $\mathbb{Z}^n$. For inputs restricted to $\{1,2,3,4\}^n$, collisions can first appear *later* than $\lfloor n/2 \rfloor$, because a kernel vector must also keep both sequences inside the alphabet. So $\lfloor n/2 \rfloor$ is a guaranteed safe depth, not necessarily the exact threshold for DNA. Brute-force results (from `verify_encoding.py`):

   | $n$ | $\lfloor n/2 \rfloor$ | first collision depth over $\{1,2,3,4\}$ |
   |---|---|---|
   | 3 | 1 | 2 |
   | 4 | 2 | 3 |
   | 5 | 2 | 3 |
   | 6 | 3 | 5 |
   | 7 | 3 | 6 |
   | 8 | 4 | 7 |

3. **Splicing.** Mature transcripts are spliced, so a transcript generally does not occur as a contiguous genomic window. In practice, match exons or pre-mRNA.
4. **No compression.** The encoding at depth $k$ has $2(n-k) \ge n$ entries for every safe $k$, each with roughly $k$ more bits than the input. It is an injective encoding, not a compressing hash.

## 7. Verification

`verify_encoding.py` checks numerically that $\operatorname{rank}(E_k) = n \iff k \le \lfloor n/2 \rfloor$ for all $n \le 40$ (exact rational arithmetic), and brute-forces first collisions over $\{1,2,3,4\}^n$ for $n \le 8$. This proof has not been machine-checked in a proof assistant.
