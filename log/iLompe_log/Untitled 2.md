$$
\require{mhchem}
\newcommand{\mCF}{\mathbf{m}^{\star}}
\newcommand{\mCFt}{\mCF_t}
\newcommand{\mCFtp}{\mCF_{t+1}}
\newcommand{\mCFtn}{\mCF_{t-1}}

\newcommand{\mDF}{\mathbf{m}^{\circ}}
\newcommand{\mDFt}{\mDF_t}
\newcommand{\mDFtp}{\mDF_{t+1}}
\newcommand{\mDFtn}{\mDF_{t-1}}

\newcommand{\BB}{\mathbb{B}}

\newcommand{\Bs}{\BB^{\star}}
\newcommand{\Bst}{\Bs_t}
\newcommand{\Bstp}{\Bs_{t+1}}

\newcommand{\Bsd}{\BB^{\star,\dagger}}
\newcommand{\Bsdtp}{\Bsd_{t+1}}

\newcommand{\Bc}{\BB^{\circ}}

\newcommand{\Hs}{\mathbb{H}^{\star}}
\newcommand{\Hc}{\mathbb{H}^{\circ}}
\newcommand{\Hz}{\mathbb{H}^{total}}
\newcommand{\GG}{\mathbb{G}}

\newcommand{\Cd}{\mathbf{C}_d}
\newcommand{\Winv}{\mathbf{C}_d^{-1}}
$$

# Recursive Input Estimation (Weighted Rate-Based Formulation)

In this framework, we estimate the **Induction Field** ($\mDFtp$) as the driver. We account for the fact that the basis functions $\Bst$ and $\Bstp$ differ due to changing conductance or grid geometry, requiring a remapping step $\mathbb{M}$ for the static field history. We also explicitly account for **Measurement Uncertainty** via the data covariance matrix $\Cd$.

## 1. The Physical Constraint (State Equation)
We enforce that the total radial magnetic field is conserved across the time step, updated by the induction term.
$$
\Bstp \mCFtp = \Bst \mCFt + \Bc \mDFtp
$$
To solve for the new static state $\mCFtp$, we project the right-hand side onto the new static basis using the geometric pseudo-inverse $\Bsdtp = (\Bstp^T \Bstp)^{-1} \Bstp^T$.

$$
\mCFtp = \underbrace{(\Bsdtp \Bst)}_{\mathbb{M}} \mCFt + \underbrace{(\Bsdtp \Bc)}_{\GG} \mDFtp
$$

We define:
* **Remapping Matrix** $\mathbb{M} = \Bsdtp \Bst$: Maps the old coefficients to the new basis to preserve the old magnetic field shape.
* **Induction Projection** $\GG = \Bsdtp \Bc$: Maps the induction forcing into the static potential parameter space.

Thus, the State Propagation Equation is:
$$
\mCFtp = \mathbb{M} \mCFt + \GG \mDFtp
$$

## 2. The Prediction Residual
We calculate the **Prediction Residual** ($\mathbf{r}_{pred}$). This represents the discrepancy between the new observations and what the *old* static field would look like if simply re-mapped to the new conductance environment (without any induction occurring).

$$
\mathbf{r}_{pred} = \mathbf{d}_{t+1} - \Hs_{t+1} (\mathbb{M} \mCFt)
$$

## 3. The Total Response Matrix
We construct the observation equation by substituting the State Propagation Equation into the standard measurement model:
$$
\mathbf{d}_{t+1} = \Hs_{t+1} \mCFtp + \Hc \mDFtp
$$
$$
\mathbf{d}_{t+1} = \Hs_{t+1} (\mathbb{M} \mCFt + \GG \mDFtp) + \Hc \mDFtp
$$
Rearranging to isolate the unknown $\mDFtp$:
$$
\mathbf{d}_{t+1} - \Hs_{t+1} \mathbb{M} \mCFt = (\Hs_{t+1} \GG + \Hc) \mDFtp
$$

We define the **Total Response Matrix** $\Hz$:
$$
\Hz = \Hs_{t+1} \GG + \Hc
$$

This yields the linear inverse problem:
$$
\mathbf{r}_{pred} = \Hz \mDFtp
$$

## 4. The Update Step (Weighted Inversion for $\mDF$)
We solve for the induction amplitudes $\mDFtp$ using **Generalized Tikhonov Regularization**. We minimize the error weighted by the inverse data covariance $\Winv$ (to account for noisy sensors) and enforce smoothness on the electric field.

The cost function to minimize is:

$$
J = (\Hz \mDFtp - \mathbf{r}_{pred})^T \Winv (\Hz \mDFtp - \mathbf{r}_{pred}) + \lambda || \mathbb{L} \mDFtp ||^2
$$

The solution is the weighted regularized least-squares estimator:

$$
\mDFtp = \left[ (\Hz)^T \Winv \Hz + \lambda \mathbb{L}^T \mathbb{L} \right]^{-1} (\Hz)^T \Winv \mathbf{r}_{pred}
$$

*Note: $\Winv$ acts as the "Inverse Measurement Noise" matrix (often denoted $\mathbf{R}^{-1}$ in Kalman filters).*

## 5. State Propagation (Deterministic Update)
Finally, we update the static field using the physical hard constraint derived in Step 1.
$$
\mCFtp = \mathbb{M} \mCFt + \GG \mDFtp
$$