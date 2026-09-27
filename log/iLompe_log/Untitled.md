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
$$

# Recursive Input Estimation (Rate-Based Formulation)

In this framework, rather than estimating the static state directly, we estimate the **input** (the induction field $\mDFtp$) required to explain the discrepancy between the new data and the previous static model. This enforces Faraday's law as a hard constraint while applying regularization to the physically active component (the induction field).

## 1. The Physical Constraint
We begin with the fundamental link between the potential and induction electric fields through the radial magnetic field $B_r$. The evolution of the static field is strictly determined by the induction field.

$$
\Bstp \mCFtp = \Bst \mCFt + \Bc \mDFtp
$$

We isolate the static state at $t+1$ by projecting the induction contribution onto the static basis functions. We define the geometric projection matrix $\GG$:

$$
\GG = \Bsdtp \Bc
$$

where $\Bsdtp$ is the purely geometric pseudo-inverse (unweighted by covariance):

$$
\Bsdtp = (\Bstp.T \Bstp)^{-1} \Bstp.T
$$

Thus, the state propagation equation is:

$$
\mCFtp = \mCFt + \GG \mDFtp
$$

## 2. The Prediction Residual
We calculate the **Prediction Residual** ($\mathbf{r}_{pred}$), which represents the data mismatch if the system had remained completely static (i.e., if $\mDFtp = 0$).

$$
\mathbf{r}_{pred} = \mathbf{d}_{t+1} - \Hs \mCFt
$$

## 3. The Total Response Matrix
We construct a **Total Response Matrix** ($\Hz$) that maps the induction amplitudes $\mDFtp$ to the observations. This matrix accounts for two simultaneous effects:
1.  The direct observation of the induction current system ($\Hc$).
2.  The observation of the *change* in the static current system caused by the induction ($\Hs \GG$).

Substituting the state propagation equation into the data equation:

$$
\mathbf{d}_{t+1} = \Hs \mCFtp + \Hc \mDFtp
$$

$$
\mathbf{d}_{t+1} = \Hs (\mCFt + \GG \mDFtp) + \Hc \mDFtp
$$

Rearranging to match the residual form:

$$
\mathbf{d}_{t+1} - \Hs \mCFt = (\Hs \GG + \Hc) \mDFtp
$$

We define the Total Response Matrix $\Hz$ as:

$$
\Hz = \Hs \GG + \Hc
$$

The linear inverse problem becomes:

$$
\mathbf{r}_{pred} = \Hz \mDFtp
$$

## 4. The Update Step (Inversion)
We solve for the optimal induction amplitudes $\mDFtp$ using Tikhonov regularization. This ensures that the **Induction Electric Field** is spatially smooth, which is physically consistent with diffusion processes.

The cost function to minimize is:

$$
J = || \Hz \mDFtp - \mathbf{r}_{pred} ||^2 + \lambda || \mathbb{L} \mDFtp ||^2
$$

The solution is the standard regularized least-squares estimator:

$$
\mDFtp = \left[ (\Hz)^T \Hz + \lambda \mathbb{L}^T \mathbb{L} \right]^{-1} (\Hz)^T \mathbf{r}_{pred}
$$

*Note: This step effectively replaces the Kalman Gain calculation for a system with fixed uncertainty.*

## 5. State Propagation
Finally, we update the static field coefficients using the hard constraint defined in Step 1. This step is deterministic, as the "physics" (induction) has already been solved for.

$$
\mCFtp = \mCFt + \GG \mDFtp
$$