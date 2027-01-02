Inference methods
=================

``jaxsedfit`` offers six ways to fit one object. Choose one with
``cfg.inference.method`` and call :meth:`jaxsedfit.JAXSEDFit.fit`, or call the
matching ``fit_*`` method directly. Every method returns a
:class:`jaxsedfit.FitResult`. ``result.samples`` maps each model parameter to an
array whose first axis indexes draws, so summaries, predictions, plots and
``save`` work the same way whichever method produced them.

.. list-table::
   :header-rows: 1
   :widths: 14 22 24 40

   * - ``method``
     - Returns
     - Typical cost (photometry)
     - Use it for
   * - ``"map"``
     - the MAP (one point)
     - seconds
     - quick looks, smoke tests, starting points
   * - ``"laplace"``
     - Gaussian draws at the MAP
     - MAP + one Hessian
     - fast uncertainties for well-constrained, near-Gaussian posteriors; large samples
   * - ``"svi"``
     - Gaussian variational draws
     - MAP + a few thousand ELBO steps
     - fast uncertainties when posteriors are correlated or mildly skewed
   * - ``"nuts"``
     - MCMC draws
     - minutes
     - accurate posteriors
   * - ``"map+nuts"`` (default)
     - MCMC draws, started at the MAP
     - minutes
     - accurate posteriors (recommended default)
   * - ``"ns"``
     - nested-sampling draws and evidence
     - longest
     - multimodal posteriors, model comparison

``"optax"`` and ``"optax+nuts"`` are kept as aliases of ``"map"`` and
``"map+nuts"``; ``result.method`` echoes the name you used. To fit many objects at
once with ``"map"``, ``"laplace"`` or ``"svi"``, see :doc:`batch`.

How to choose
-------------

* Start with ``"map"`` to check that the model can describe the data (look at the
  SED plot and the residuals) before spending time on uncertainties.
* Use ``"map+nuts"`` for results you will publish, and whenever the posterior may
  be multimodal, strongly non-Gaussian, or pushed against a prior bound.
* Use ``"laplace"`` or ``"svi"`` when you need uncertainties for many objects, or a
  fast first estimate. Check them against ``"map+nuts"`` on a few representative
  objects before relying on them for a new kind of data.
* Use ``"ns"`` when the posterior is multimodal or you need the evidence.

MAP (``"map"``)
---------------

The maximum a posteriori point: the most probable parameters given the data and the
priors. The single-object fitter runs four independent optimizations
with seeds spaced by ten, starting at the configured seed. For models
that sample the hot-dust wavelength, MAP uses the same unconstrained
mode search as Laplace below. This includes MAP initialization for SVI
and NUTS. For other models all four starts use Adam and the lowest
finite negative log posterior after the last full-model update wins.

Each Adam start uses the full ``map_steps`` budget. With ``staged_map=True``,
it first fits the continuum for ``staged_steps`` (default ``max(1, map_steps // 3)``).
The fitter records the scores, seeds and convergence diagnostics in
``map_result["starts"]`` and the selected index in ``map_result["best_start"]``.
The saved HDF5 bundle includes these diagnostics under ``map_starts``.
Call ``fit_map`` once per object. An outer restart loop would multiply the
number of optimizations.

.. code-block:: python

   cfg.inference.method = "map"
   cfg.inference.map_steps = 1500
   result = JAXSEDFit(cfg).fit()
   result.samples["log_stellar_mass"]  # shape (1,): the MAP

A MAP is a single point. It carries no uncertainty, and for skewed posteriors it can
differ from the posterior median by a few tenths of a dex.

Laplace approximation (``"laplace"``)
-------------------------------------

Laplace uses first-order propagation around MAP for both parameters and
model predictions. It computes the Hessian in unconstrained coordinates
and floors its eigenvalues at one before inversion. For a derived quantity
with Jacobian J, the resulting covariance is J H⁻¹ Jᵀ. Opposite perturbations
keep marginal medians at MAP. An odd draw count includes the central point.
These draws are paired, and Gaussian tails can cross physical bounds.

Use ``predict()`` for model outputs. For a custom JAX function of the sites,
use ``jaxsedfit.fitting.approximate.linearized_values(fn, center, samples)``
with the median of each sample array as its center. Applying a nonlinear
function directly to each draw reintroduces higher-order terms.

.. code-block:: python

   cfg.inference.method = "laplace"
   cfg.inference.num_samples = 400
   fitter = JAXSEDFit(cfg)
   result = fitter.fit()
   fitter.approx_result["hessian_min_eigenvalue"]

Single-object Laplace fits start from four Adam solutions unless the
model samples the hot-dust wavelength (``hot_lam`` or ``log_hot_lam``).
In that case two starts use Adam and two go directly to L-BFGS-B from
prior medians with different dust and continuum settings. Targets outside
the prior support are skipped. Direct starts record the applied values
in ``initial_values`` and have zero Adam steps.

All four starts run curvature-scaled L-BFGS-B in the unconstrained coordinates of
the Laplace density, including the log Jacobian. This changes the objective
from the Adam initialization. Compare final losses only with each other.
The lowest certified loss wins. Each start records the initial potential,
iteration count, gradient, curvature and estimated remaining improvement.
Where L-BFGS-B stalls, trust-region Newton steps finish the refinement.
A start is certified when the Hessian has no negative eigenvalue and the
remaining offset is small in units of the posterior widths
(``scaled_gradient`` and ``decrement``). Widths above 2 in unconstrained
coordinates count as 2. If a check fails or any raw gradient exceeds 1, the
point is first moved toward the valley floor, and the checks must pass there
and again after a Newton step with a new gradient and Hessian. This rejects
most points on the wall of a narrow curved valley, but it is a local test and
cannot exclude all of them. The raw
``max_gradient`` alone does not reject a start, since it depends on the scale of
each parameter. If none of the four starts is certified, up to four more are
tried, one at a time, until one is. The fit fails if all eight fail.

For hot-dust fits, retries run only if the best certified solution has
``sed_reduced_chi2`` above 5 (using the fitted photometric errors) or
a sampled AGN systematic width above 0.5. Otherwise the usual four
starts require no additional model evaluations. Two retries reset dust
and systematic parameters from the same certified solution.

Joint spectrum and photometry fits with positive, unmasked optical PSF
detections (observed wavelengths 3000–10000 Å) then try up to four
additional starts. Each reuses one of the first four initial points
and scales a lightly reddened disk using the median observed-to-disk
flux ratio. These ``photometry_retry`` records identify the original
start in ``parent_start`` and the overrides in ``initial_values``.
All parameters remain free under the same priors and likelihood.
The lowest certified potential across all attempts wins, including
the original solution. There are at most fourteen attempts.

For refined fits, ``map_result["losses"]`` contains only the winning
potential. The winning start's Adam history is in ``adam_losses``, empty
for direct starts and dropped when compacting the NUTS warm start.
The selected Hessian is reused for uncertainty propagation. Refinement can
require several Hessian evaluations per start. Batched fits keep the best of
four Adam solutions but do not run this single-object refinement.

The approximation is accurate when the posterior is close to Gaussian around
its peak, which is typical for well-measured quantities such as the stellar mass of
a galaxy with good photometry. It is unreliable when:

* the posterior has several modes (the Gaussian only describes the one the MAP found);
* a parameter sits against a prior bound (for example a line flux consistent with zero);
* parameters are tied together by a strongly curved degeneracy.

If ``approx_result["hessian_min_eigenvalue"]`` is zero or negative, the Hessian was
not positive definite. Treat that object's uncertainties as unreliable.

Variational inference (``"svi"``)
---------------------------------

The MAP, followed by stochastic variational inference: a Gaussian in unconstrained
space is fitted to the posterior by maximizing the evidence lower bound (ELBO),
starting at the MAP. Unlike the Laplace approximation, which uses the curvature at
one point, SVI adapts the Gaussian to the posterior over the region it covers, so it
copes better with correlated and mildly skewed posteriors. It is still a single
Gaussian, with the same limitations for multimodal posteriors.

.. code-block:: python

   cfg.inference.method = "svi"
   cfg.inference.svi_steps = 2000         # optimization steps
   cfg.inference.svi_learning_rate = None  # None uses learning_rate
   cfg.inference.svi_num_particles = 4     # Monte Carlo draws per step
   cfg.inference.svi_full_rank = True      # full covariance; False for diagonal
   cfg.inference.num_samples = 400
   fitter = JAXSEDFit(cfg)
   result = fitter.fit()
   fitter.approx_result["losses"]  # negative ELBO per step; check that it has flattened

The full-rank Gaussian corresponds to NumPyro's ``AutoMultivariateNormal`` guide and
the diagonal one to ``AutoNormal``. If the loss has not flattened by the last step,
increase ``svi_steps`` or ``svi_learning_rate``.

NUTS (``"nuts"`` and ``"map+nuts"``)
------------------------------------

The No-U-Turn Sampler, a Hamiltonian Monte Carlo method, draws from the full
posterior with no Gaussian assumption. ``"map+nuts"`` runs the MAP first and starts
the chains there, which shortens warmup. With ``"nuts"``, the chains also start from
the MAP while ``use_map_init=True`` (the default). See the NUTS settings in
:class:`jaxsedfit.InferenceConfig` (``num_warmup``, ``num_samples``,
``num_chains``, ``target_accept_prob``, ``dense_mass``, ``max_tree_depth``).

.. code-block:: python

   cfg.inference.method = "map+nuts"
   cfg.inference.num_warmup = 200
   cfg.inference.num_samples = 200
   cfg.inference.target_accept_prob = 0.85
   cfg.inference.dense_mass = "blocks"
   cfg.inference.max_tree_depth = 8

Fewer warmup and posterior draws are fine for notebooks and tests; increase them
for published results.

``dense_mass="blocks"`` (the default) learns the covariance only within groups of
related parameters (host, AGN continuum, torus, spectral lines). By default the
model is also sampled in better-conditioned coordinates that leave the posterior
unchanged: an exact normalization coordinate
(``reparameterize_normalizations=True``) and, in joint fits, standard-normal
coordinates for the Fe II and Balmer-continuum priors
(``reparameterize_spectral_features=True``). Set either to ``False`` for a
controlled comparison.

XLA compiles a large model's gradient slowly and with a lot of memory when the gradient
sits inside NUTS's tree-building loops. By default (``nuts_gradient_callback=True``)
the gradient is compiled once on its own and NUTS calls it from the loops, which makes
compiling a joint fit take seconds instead of minutes and cuts the memory severalfold,
for a few percent slower sampling. Set it to ``False`` to compile the gradient inside
the sampler instead.

If NUTS keeps reaching the maximum tree depth:

1. check the MAP with a ``"map"`` fit, and inspect the printed NumPyro diagnostics;
2. fix ``cfg.likelihood.systematics_width`` at a reasonable value, which removes a
   common model-error degeneracy;
3. only then increase ``max_tree_depth``, which can multiply the run time without
   improving the geometry.

Nested sampling (``"ns"``)
--------------------------

Nested sampling with ``jaxns`` explores the whole prior volume, so it handles
multimodal posteriors and returns the Bayesian evidence. It is the slowest option.
It needs the optional dependency: ``pip install "jaxsedfit[ns]"`` (see :doc:`installation`).
Its settings are the ``ns_*`` fields of :class:`jaxsedfit.InferenceConfig`.

.. code-block:: python

   cfg.inference.method = "ns"
   cfg.inference.ns_num_live_points = 200
   cfg.inference.ns_dlogz = 0.1
