Release Notes
=============

0.1.7
-----

* Improved spatial fork speed estimates from replication timing and fork
  directionality. The fit reduces the influence of large timing errors and
  favours a reference speed where the data provide little information.
* Added an optional reference speed, adjustable fit iterations and adaptive
  fitting for this route. Linear fits retain the selected timing anchor
  when inputs change. Periodic fits estimate the offset automatically.
* Added **Paired fit** for linear spatial fork speed. It jointly estimates
  speed, timing and fork directionality with a chosen mean speed, a penalty
  on abrupt speed changes and optional exclusion of padded bins.
* Added **Bidirectional fit** to estimate spatial fork speed from both
  reverse mappings with the measured profiles held fixed. Each covered
  stretch has its own timing offset. The speed preview and download
  both retain the mean speed in gaps to preserve chromosome coordinates.
* Added an optional K562 chromosome 1 preset for prepared 1 kb tracks.
  Automatic RFD mapping in Python now follows the app's deterministic
  timing-gradient route for spatial initiation and speed profiles
  without stalls, speed variation or a limiting firing factor.

0.1.6
-----

* Reduced app startup time and memory use, and made revisiting pages faster.
  The app now displays “Launching DNAscape” while it applies saved settings.
* Sped up Mapping calculations for replication timing, replicated fraction,
  fork directionality and fork densities. Reduced memory use when fitting
  and resampling large profiles.
* Accelerated Simulation, especially for periodic regions, stalled forks
  and simulations that track replication over time.

0.1.5
-----

* Accelerated initiation rate fitting from replication timing or replicated
  fraction when fork speed varies in space, time or both. The improvements
  cover constant, spatial, temporal and space–time initiation rates.
* Reused fork travel calculations across iterations and reduced repeated
  work when fitting large regions in blocks.

0.1.4
-----

* Accelerated adaptive fitting of spatial initiation rates from replication
  timing and spatial fork speed by reusing calculations across iterations.
* Reduced memory use when fitting fork speed from time-dependent initiation
  rates and simplified memory warnings.
* Added Gaussian smoothing in Data Manager and corrected smoothing across
  gaps between peaks when missing values are filled with zero.
* Added heatmap views for one-dimensional profiles, custom heatmap colours
  and a screen colour picker in supported browsers.
* Corrected heatmap SVG exports after axis changes and made standard
  deviation bands editable as filled regions.
* Preserved Whole region and Periodic settings independently in Mapping
  and Simulation when changing inputs.

0.1.3
-----

* Added local RAM and cached-history budgets in Settings, with clearer reporting
  of app memory, available system RAM and safety headroom.
* Local Mapping now selects exact memory-bounded calculation paths when needed,
  retaining the selected resolution and avoiding unnecessary dense allocations.
* Large Mapping downloads use temporary files and direct HTTP transfers instead
  of storing complete exports and compression copies in RAM. This also applies
  to cached Mapping results; temporary files are cleaned up after transfer.
* Reset to defaults now cancels active and pending local simulations, including
  runs left behind after a page reload, before allowing another simulation.

0.1.2
-----

* Unified Developer code downloads across Data Manager, Mapping, Simulation
  and Analysis. Scripts include original uploads, preserve local replacements,
  group editable settings, and support notebooks and repeatable Python calls.
* Added spatial stalling densities and recovery times/rates to Simulation,
  with aligned uploads, independent stochastic speed controls, and Developer scripts.
* Preserved censored replication arrivals at the cutoff instead of counting
  them as completed. Incomplete runs are identified in the Simulation summary.
* Corrected stalled-fork counts for permanent stalls and pauses extending past
  the recording window or simulation cutoff. Active/total counts and directional
  fork-density fields now include unfinished heads and agree with each other.
* Removed the Directional fork densities route for Mapping's Replicated fraction target.
* Accelerated raw Mapping CSV/TSV downloads with bounded numeric formatting and
  reused immutable result arrays, retaining full precision and existing file contents.
  Large replicated-fraction downloads use faster lossless gzip/ZIP compression.

0.1.1
-----

* Show Reverse order in plot settings only when multiple curves share a plot.

* Reduced first-click delays on Render by preparing shared workflow imports at
  startup when memory headroom permits. Visitor pages remain lazy and isolated;
  low-memory services retain deferred imports.
* Isolated NiceGUI preferences by client and persisted them in namespaced
  browser localStorage. Theme, interface and export changes no longer affect
  other visitors; reset clears only this browser's DNAscape preferences.
* Background calculations and exports receive explicit settings snapshots.
  Headless recipes use independent scopes instead of temporarily changing
  process-wide preview settings. Hosted memory safeguards remain in place.
* Time-only initiation and fork-speed uploads now retain their complete row
  of time samples, without a value-column selector or per-column batch expansion.
* Reduced source interpolation, travel-coordinate and Weibull-field overhead
  when fitting space-time fork speed from space-time initiation and timing.
* Timing uploads no longer select every numeric column for independent fits
  automatically. Space-time initiation uploads retain their complete matrix.
* Accelerated temporal and space-time fork-speed fitting with shared source-cell
  edges, compact characteristic caches and smaller temporal adjoints. Unused
  final adjoints are skipped while preserving fit grids and stopping rules.
* Local replicated-fraction mapping now processes chromosome-scale native grids
  in bounded blocks, with temporary disk-backed outputs and full-resolution exports.
* Reduced travel-coordinate inversion and interpolation-adjoint overhead while
  retaining the numerical model, fit grids, objectives and stopping rules.
* Removed the persistent Render input-limit notices from Mapping and Simulation.
* Improved adaptive-fitting ETA estimates using measured phase costs and the
  remaining work on each refinement grid.
* Corrected periodic directionality smoothing, circular preview extent and
  exact opposing-fork arrival ties in Simulation. Mapping event targets now
  offer only the Initiation rate + Fork speed route.
* Replicated-fraction previews default to 1.5 times the latest local median
  replication time while retaining the complete computed data.
* Removed the prototype badge from the app header.
* Limited Render cached history to 4 MiB per tab and 8 MiB shared per process,
  with configurable retention, workflow history off by default and expired
  session cleanup. Oversized cache entries are skipped before insertion.
  Deleted upload controls also release callbacks that retain page data.
* Render Mapping and Simulation now accept one constant or profile per input,
  with replacement uploads and server checks before batch materialisation.
  Local multiple-constant and multiple-profile workflows remain available.
* Fixed memory pressure during final space-time initiation refinement with
  overlapping spatial FFT neighbourhoods, fewer temporary arrays and adaptive
  output batches. The final accepted proposal skips its unused adjoint.
* Heat-map previews no longer scan the full target for hidden histogram
  controls; refinement progress identifies work at the selected resolution.
* Added Render-only memory detection, allocation checks, shared heavy-job
  admission and bounded caches, with warnings linking to local installation.
* Restored fast convolutions for hosted timing fits, with bounded working
  arrays, reusable kernel caches and derivatives only for accepted proposals.
  Time-dependent fits batch uniform histories; space-time initiation fits
  with constant fork speed use exact cone convolutions in FFT time blocks.
* Corrected hosted BigWig conversion when inspection has no array shape;
  memory admission uses the resolved genomic bins.

* Reorganised the documentation into Getting started, App guide, Python and
  notebooks, and Core concepts, with each chapter's subsections on one page.
* Renamed the shared app controls section to User interface.
* Added the unified mapping framework and the Nature Communications paper
  to Core concepts.
* Updated the main page with a concise contents list, overview, citation and
  contact information.
* Aligned Installation and Quickstart with the README's app installation
  command and current data preparation, mapping and simulation walkthrough.
* Simplified Installation by removing virtual environment and automatic
  browser-opening instructions, and capitalised section and subsection titles.
