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

\newcommand{\ms}{\mathbf{m}^{\star}}
\newcommand{\mst}{\ms_t}
\newcommand{\mstp}{\ms_{t+1}}
\newcommand{\mstn}{\ms_{t-1}}

\newcommand{\mc}{\mathbf{m}^{\circ}}
\newcommand{\mct}{\mc_t}
\newcommand{\mctp}{\mc_{t+1}}
\newcommand{\mctn}{\mc_{t-1}}

\newcommand{\bmstp}{\widetilde{\mathbf{m}}^{\star}_{t+1}}
\newcommand{\bmctp}{\widetilde{\mathbf{m}}^{\circ}_{t+1}}

\newcommand{\Br}{B_r}
\newcommand{\Brt}{B_{r,t}}
\newcommand{\Brtp}{B_{r,t+1}}
\newcommand{\dBr}{\Delta \Br}
\newcommand{\dBrt}{\Delta \Brt}
\newcommand{\dBrtp}{\Delta \Brtp}

\newcommand{\BB}{\mathbb{B}}

\newcommand{\Bs}{\BB^{\star}}
\newcommand{\Bst}{\Bs_t}
\newcommand{\Bstp}{\Bs_{t+1}}
\newcommand{\Bstn}{\Bs_{t-1}}

\newcommand{\Bsd}{\BB^{\star,\dagger}}
\newcommand{\Bsdt}{\Bsd_t}
\newcommand{\Bsdtp}{\Bsd_{t+1}}
\newcommand{\Bsdtn}{\Bsd_{t-1}}
\newcommand{\bBsdtp}{\widetilde{\mathbb{B}}^{\star,\dagger}_{t+1}}

\newcommand{\Bc}{\BB^{\circ}}
\newcommand{\Bct}{\Bc_t}

\newcommand{\Bcd}{\BB^{\circ,\dagger}}
\newcommand{\Bcdt}{\Bcd_t}
\newcommand{\Bcdtp}{\Bcd_{t+1}}
\newcommand{\Bcdtn}{\Bcd_{t-1}}
\newcommand{\bBcdtp}{\widetilde{\mathbb{B}}^{\circ,\dagger}_{t+1}}

\newcommand{\PP}{\mathbb{P}}

\newcommand{\Ps}{\PP^{\star}}
\newcommand{\Pst}{\Ps_{t}}
\newcommand{\Pstp}{\Ps_{t+1}}
\newcommand{\Pstn}{\Ps_{t-1}}

\newcommand{\bPstp}{\widetilde{\mathbb{P}}^{\star}_{t+1}}

\newcommand{\Pc}{\PP^{\circ}}
\newcommand{\Pct}{\Pc_{t}}
\newcommand{\Pctp}{\Pc_{t+1}}
\newcommand{\Pctn}{\Pc_{t-1}}

\newcommand{\bPctp}{\widetilde{\mathbb{P}}^{\circ}_{t+1}}

\newcommand{\CC}{\mathbb{C}}

\newcommand{\Cs}{\CC^{\star}}
\newcommand{\Cst}{\Cs_{t}}
\newcommand{\Cstp}{\Cs_{t+1}}
\newcommand{\Cstn}{\Cs_{t-1}}

\newcommand{\bCstp}{\widetilde{\mathbb{C}}^\star_{t+1}}

\newcommand{\Cc}{\CC^{\circ}}
\newcommand{\Cct}{\Cc_{t}}
\newcommand{\Cctp}{\Cc_{t+1}}
\newcommand{\Cctn}{\Cc_{t-1}}

\newcommand{\bCctp}{\widetilde{\mathbb{C}}^{\circ}_{t+1}}

\newcommand{\Hs}{\mathbb{H}^{\star}}
\newcommand{\Hc}{\mathbb{H}^{\circ}}
$$

# Technique
In this Section, we describe how the data assimilation framework *Lompe* is extended allowing for time-dependence by incorporating the ionospheric induction electric field. Temporal stabilization can be achieved in numerous ways, e.g. splines, but inclusion of $E_{ind}$ provides a physical description of how the system changes. In Section ?, we describe how $E_{ind}$ and $E_{pot}$ can be linked through the radial magnetic field on a 2D ionosphere using Faraday's induction law. In Section ?, we describe how Kalman filtering is used to estimate the time-dependent ionospheric current system.

## Linking the potential and induction electric fields
 
The potential and inductive ionospheric electric fields can be represented by a CF and DF SECS, respectively. Either of these electric fields generate a DF ionospheric electric current that is the source of magnetic perturbation below the ionosphere. Thus, the magnetic field perturbation below the ionosphere may be written as a superposition of these two sources
$$
\begin{equation}
B = B^{\star}+B^{\circ}.
\end{equation}
$$
Here, $\star$ and $\circ$ denote the contributions from the DF and CF electric fields, respectively.



The magnetic field can be represented as a superposition of contributions from the potential and inductive ionospheric electric fields. The potential and inductive electric fields may be represented by a CF and DF SECS, respectively. Either of these electric field generate a DF electric current that is the source of a 


The potential and induction electric field can be related through the radial magnetic field component on the ionosphere considering it is the only component continuous the boundary layer assuming the ionosphere to an infinitely thin spherical shell.
$$
\begin{equation}
    \Brtp = \Brt + \dBrtp
\end{equation}
$$

The radial magnetic field component at time $t$ may be represented as superposition of contributions from the potential electric field and induction electric field.  of  CF and DF SECS.
$$
\begin{equation}
    \Brt = \Bst \mst + \Bct\mct
\end{equation}
$$
Here, $\mst$ and $\mct$ are vectors containing the CF and DF SECS model parameters for time $t$. The $\Bst$ and $\Bct$ contain the relationship between $\ms$ and $\mc$ and the magnetic field below the ionosphere.

Assuming that the induction electric field between two time steps is constant, the discrete temporal derivative of the radial magnetic field on the ionosphere may calculated as
$$
\begin{equation}
    \dBrt = \Bst\mst - \Bstn\mstn
\end{equation}
$$
Additionally, the temporal derivative may also be calculated as the negative curl of E, following Faraday, using the DF SECS identity 
$$
\begin{equation}
    \dBrt = \mathbb{V}^{\circ}\mct
\end{equation}
$$
Here, $\mathbb{V}^{\circ}$ is a matrix computing the negative curl. $\mct$ is 

We may write
$$
\begin{equation}
\Bstp\mstp=\Bst\mst+\mathbb{V}^{\circ}\mct
\end{equation}
$$
Expressions for $\mstp$ and $\mctp$ can be found by rearranging
$$
\begin{equation}
    \mstp=\Bsdtp\left[\Bst\mst+\mathbb{V}^{\circ}\mctp\right]
\end{equation}
$$
$$
\begin{equation}
    \mct=\mathbb{V}_{t}^{\circ,\dagger}\left[\Bstp\mstp-\Bst\mst\right]
\end{equation}
$$
The pseudo inverse design matrices can be written as
$$
\begin{equation}
    \Bsdtp=\Pstp{\Bstp}^T\left(\Cst + \Cctp\right)^{-1}
\end{equation}
$$
$$
\begin{equation}
    \Bcdtp = \Pctp{\Bc}^T\left(\Cst + \Cstp\right)^{-1}
\end{equation}
$$





Matrix format of fundamental statement.
$$
\begin{equation}
    \Bstp\mstp=\Bst\mst+\Bc\mctp
\end{equation}
$$

Expressions for $\mstp$ and $\mctp$ can be found by rearranging
$$
\begin{equation}
    \mstp=\Bsdtp\left[\Bst\mst+\Bc\mctp\right]
\end{equation}
$$
$$
\begin{equation}
    \mctp=\Bcdtp\left[\Bstp\mstp-\Bst\mst\right]
\end{equation}
$$
The pseudo inverse design matrices can be written as
$$
\begin{equation}
    \Bsdtp=\Pstp{\Bstp}^T\left(\Cst + \Cctp\right)^{-1}
\end{equation}
$$
$$
\begin{equation}
    \Bcdtp = \Pctp{\Bc}^T\left(\Cst + \Cstp\right)^{-1}
\end{equation}
$$
Here, $\Pst$ and $\Pct$ are the posterior model covariance matrices
$$
\begin{equation}
    \Pstp=\left[{\Bstp}^T\left(\Cst + \Cctp\right)^{-1}\Bstp\right]^{-1}
\end{equation}
$$
$$
\begin{equation}
    \Pctp = \left[{\Bc}^T\left(\Cst + \Cstp\right)^{-1}\Bc\right]^{-1}
\end{equation}
$$
The posterior model covariance projected into either $\Br$ and $\dBr$ is
$$
\begin{equation}
    \Cst = \Bst\Pst{\Bst}^T
\end{equation}
$$
$$
\begin{equation}
    \Cct = \Bc\Pct{\Bc}^T
\end{equation}
$$

## Predict
Following the Kalman filter syntax the prediction can be written as
$$
\begin{equation}
    \widetilde{\mathbf{m}}_{t+1} = \mathbb{A}\mathbf{m}_t
\end{equation}
$$
and
$$
\begin{equation}
    \widetilde{\mathbb{P}}_{t+1} = \mathbb{A}\mathbb{P}_{t}\mathbb{A}^T + \mathbb{Q}
\end{equation}
$$
The matrix equation can be split in to for easier overview
$$
\begin{equation}
    \begin{split}
        \bmstp &= \mathbb{A}_{11}\mst + \mathbb{A}_{12}\mct \\
        \bmctp &= \mathbb{A}_{21}\mst + \mathbb{A}_{22}\mct
    \end{split}
\end{equation}
$$
Here, we assume that the induction electric field is the same as in the previous time step. Thus
$$
\begin{equation}
    \bmctp = \mathbb{0}\mst + \mathbb{I}\mct = \mct
\end{equation}
$$
While for $\bmstp$ we use the coupling function. Thus
$$
\begin{equation}
    \bmstp = \bBsdtp\Bs\mst + \bBsdtp\Bc\mct
\end{equation}
$$
In conclusion $\mathbb{A}$ is 
$$
\begin{equation}
    \mathbb{A} = \begin{bmatrix}
        \mathbb{A}_{11} & \mathbb{A}_{12} \\
        \mathbb{A}_{21} & \mathbb{A}_{22} 
    \end{bmatrix} = \begin{bmatrix}
        \bBsdtp\Bs & \bBsdtp\Bc \\
        \mathbb{0} & \mathbb{I} 
    \end{bmatrix}
\end{equation}
$$
Now, let us expand on $\bBsdtp$
$$
\begin{equation}
    \bBsdtp = \bPstp{\Bstp}^T\left(\Cst + \Cct\right)^{-1}
\end{equation}
$$
$$
\begin{equation}
    \bPstp = \left[{\Bstp}^T\left(\Cst + \Cct\right)^{-1}\Bstp\right]^{-1}
\end{equation}
$$
$$
\begin{equation}
    \Cct = \Bc\Pct{\Bc}^T
\end{equation}
$$
With the the dynamic model function constructed we may move on to the update step

## Update
The observations of the system can be written as a superposition of contributions from the potential and induction electric field
$$
\begin{equation}
    \mathbf{d} = \Hs\mstp + \Hc\mctp
\end{equation}
$$
This can be put in terms of the predicted model by added a misfit $\mathbf{r}$
$$
\begin{equation}
    \mathbf{d} = \Hs\bmstp + \Hc\bmctp + \mathbf{r}
\end{equation}
$$
$\bmctp$ can be replaced $\bmstp$ and $\mst$
$$
\begin{equation}
    \mathbf{d} = \Hs\bmstp + \Hc\bBcdtp\left[\Bstp\bmstp-\Bst\mst\right] + \mathbf{r}
\end{equation}
$$
Here, $\bBcdtp$ is 
$$
\begin{equation}
    \bBcdtp = \bPctp{\Bc}^T\left(\Cst + \bCstp\right)^{-1} = \Pct{\Bc}^T\left(\Cst + \Bstp\bPstp{\Bstp}^T\right)^{-1}
\end{equation}
$$
Rearrange and get
$$
\begin{equation}
    \mathbf{r} = \mathbf{d}' - \left[\Hs + \Hc\bBcdtp\Bstp\right]\bmstp 
\end{equation}
$$
where
$$
\begin{equation}
    \mathbf{d}' = \mathbf{d} + \Hc\bBcdtp\Bst\mst
\end{equation}
$$
$$
\begin{equation}
    \mathbf{d} = \Hs\bmstp + \Hc\bmctp + \mathbf{r} = \Hs\bmstp + \Hc\mct + \mathbf{r}
\end{equation}
$$
$$
\begin{equation}
    \mathbf{r} = \mathbf{d} - \Hs\bmstp - \Hc\mct
\end{equation}
$$
Moving the constants over the left hand side
$$
\begin{equation}
    \mathbf{d}' = \mathbf{d} + \Hc\Bcdtp\Bst\mst = \left[\Hs + \Hc\Bcdtp\Bstp\right]\mstp=\mathbb{H}\mstp
\end{equation}
$$
However, we are working with the predicted version of $\mstp$
$$
\begin{equation}
    \widetilde{\mathbf{d}}' = \mathbf{d} + \Hs\bBcdtp\Bst\mst = \widetilde{\mathbb{H}}\bmstp
\end{equation}
$$
$$
\begin{equation}
    \widetilde{\mathbb{H}} = \Hs + \Hc\bBcdtp\Bstp
\end{equation}
$$
$$
\begin{equation}
    \bBcdtp = \bPctp{\Bc}^T\left(\Cst + \bCstp\right)^{-1} = \Pct{\Bc}^T\left(\Cst + \Bstp\bPstp{\Bstp}^T\right)^{-1}
\end{equation}
$$
Let's continue
$$
\begin{equation}
    \mathbf{r} = \mathbf{d}' - \widetilde{\mathbb{H}}\bmstp
\end{equation}
$$
$$
\begin{equation}
    \mathbb{R}' = \mathbb{R} + \Hc\Bcdtp\Bst\Pst{\Bst}^T{\Bcdtp}^T{\Hc}^T
\end{equation}
$$
$$
\begin{equation}
    \mathbb{S} = \mathbb{H}\bPstp\mathbb{H}^T + \mathbb{R}'
\end{equation}
$$
$$
\begin{equation}
    \mathbb{K} = \bPstp\mathbb{H}^T\mathbb{S}^{-1}
\end{equation}
$$
$$
\begin{equation}
    \mstp = \bmstp + \mathbb{K}\mathbf{r}
\end{equation}
$$
$$
\begin{equation}
    \Pstp = \bPstp - \mathbb{K}\mathbb{S}\mathbb{K}^T
\end{equation}
$$
