# Changelog

All notable changes to 3D ICE are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- The README, `CITATION.cff` and `codemeta.json` cite the Zenodo archive of the releases:
  10.5281/zenodo.24515887 for every version and 10.5281/zenodo.24515888 for v0.4.1, which the JOSS
  draft's software reference now cites too. The README carries the DOI badge.

### Fixed

- The explorer pages of both editions load Space Grotesk and IBM Plex Mono from this site, as
  the home page does its typefaces, and no longer from Google Fonts. Where Google's font host is
  slow or out of reach, as it can be from mainland China, those pages and the home page's 3D
  preview stayed blank until the request timed out. The font files and weights are the ones
  Google served, so the pages look the same. `static/fonts/` and the compatibility bundle gain
  IBM Plex Mono.

## [0.4.1] — 2026-11-24

A worked example of the ISMIP6 projections to 2300 with the figure scripts of the Earth and
Space Science report, observed ocean layers, the grounding line, Greenland outlet catchments,
an edition switch and a data tower on the home pages.

### Added

- `examples/ismip6-projection.mjs` (`npm run example:ismip6`), a worked example of the
  ISMIP6-2300 projection layer. It decodes the three ensemble-mean packages (expAE10, expAE05
  and expAE14) with the explorer's own projection module, rebuilds each keyframe by flotation
  on the static BedMachine bed, and reports the grounded and floating area, the sea-level rise
  implied by the loss of ice above flotation, and the mean and range of the same eight models'
  published values. It does so for the ice sheet and for each drainage basin of MEaSUREs
  Antarctic Boundaries v2, with the ice rises and islands and the cells outside every outline
  reported beside the basins, so that the parts add up to the whole. `--json` writes the same
  as JSON, and `--cell-area grid` reproduces the packages' own validation figures.
  `docs/example.md` gains it as section 3, and `tests/js/ismip6-example.test.mjs` pins every
  figure it reports.
- `paper/ess/`, the scripts and data behind Figures 1-5 of the Technical Report on 3D ICE
  submitted to AGU's *Earth and Space Science*. Playwright scripts capture the explorer views,
  matplotlib scripts draw every figure at AGU's print size and stop on any label under 8 pt,
  and `data/` holds the worked example's output for the three experiments, which
  `make_data.sh` writes again byte for byte. Its README lists the versions used. The
  manuscript itself is not in the repository.
- Observed ocean around Antarctica in the research edition, from the OCEAN ICE project's
  compilations (CC BY 4.0), as two layers under *Ocean and ice shelves*:
  - *Seafloor water, observed*: the Conservative Temperature or Absolute Salinity of the lowest
    150 m of the water column (Schmidtko et al., 2014), from the OCEAN ICE Southern Ocean
    Climatology (Zhou, Dutrieux & Giulivi, 2024; version 2), which maps about 819,000 ship,
    Argo and seal profiles along the bathymetry. It is drawn on the open-ocean seafloor of
    every Antarctic terrain, for every profile (1972–2023) or the profiles since 2000; where
    no profile lay inside the mapping ellipse it is stippled, which the visitor can switch off.
    It shows the warm Circumpolar Deep Water on the Amundsen and Bellingshausen shelves, where
    WAOM2 is near freezing (Pine Island Bay: +1.07 °C). Ice-shelf cavities are left empty. A
    click reads the water, the pressure of the climatology's seafloor and how much of it had a
    profile nearby. `scripts/prepare_ocean_ice_seafloor.py` packs it on the 10 km BedMachine grid
    (3.9 MB) and `js/ocean-seafloor.js` samples it onto the terrain shown.
  - *Ocean profiles*: where and when the ocean was measured, every ship CTD, Argo and seal
    profile of the OCEAN ICE compilation (Zhou et al., 2026) inside the view, 442,829 from 1970
    to 2025, as points on the sea surface coloured by platform, a year at a time with playback,
    or all at once; a chart counts them by year and platform. A click shows the profile's
    temperature and salinity against depth, from a curves package (16 MB) fetched on the first
    click. `scripts/prepare_ocean_ice_profiles.py` and `js/ocean-profiles.js`.
  The projection and the rebound switch both off, as they do the other layers drawn on
  today's bed. `js/polar-projection.js` gains the inverse projection for the readouts.
- A second set of Greenland basins in the research edition: the outlet catchments of
  Mankoff et al. (2020), the ice that drains to each outlet at the margin of the ice sheet
  and the glaciers around it, routed at ice-overburden water pressure (k = 1.0; GEUS
  Dataverse, version 8, CC0). A *Basin set* chooser under *Basins* switches between them
  and Mouginot & Rignot's seven regions, which stay the default and the ones the place
  search finds; `?preset=greenland-outlet-catchments` opens on them. Of the 23,906 catchments
  on Mankoff's 100 m grid, most are a few cells at the margin, so the layer draws the
  divides between the 3,126 of at least 10 km² (97% of the ice area), on ice at least 150 m
  thick, unlabelled. `scripts/prepare_mankoff_basins.py` stores each divide once, simplified
  to 250 m, in a 332 KB package (118 KB compressed), and `js/basin-divides.js` decodes it.
- The grounding line, in both editions: the edge of grounded ice wherever it meets floating
  ice or the ocean, drawn as a dark line on the ice surface. It is traced in the browser from
  the grounded and floating ice of the terrain on screen, every terrain of both regions, so
  it matches the drawn ice shelves cell for cell; where grounded ice meets the ocean directly,
  as at Greenland's tidewater glaciers, the line is the ice front, and against ice-free land
  there is none. While the ISMIP6 projection plays, the line is traced again from each frame
  and retreats with the projected ice. With the ice surface hidden it rides on the ice base,
  then on the bed. The rebound switches it off, as it does the other layers drawn on today's
  ice, and the research panel puts it back afterwards. In the research edition it is a chip in
  *Scene*. The public edition gives it a row and an explainer under *The ice and the land
  beneath*, which makes that panel 1,013 px tall with nothing on, and the tour's *Where the
  ice meets the sea* stop draws it. `js/grounding-line.js` holds the tracing, unit-tested on
  the shipped terrains.
- An edition switch in the panel of both editions, beside the language switch: *Public |
  Research* (*科普版 | 专业版*). It opens the other edition in the same language and at the
  region on screen, and the analytics counts it as an entry to that edition.
- The site's icon in front of the 3D ICE wordmark.
- A data tower on both home pages, in place of the Antarctica and Greenland preview
  sections: every dataset of a region drawn as one layer of a glass stack, 13 for Antarctica
  and 9 for Greenland, from the ice surface down through the ice, the ocean and the bed to the
  rebound and the grounding line. The stack turns slowly (not under reduced motion), turns
  further and tilts when dragged, and lights a layer and its label under the pointer; a click
  opens the layer in the public edition if it has it, otherwise in the research edition. A
  label names the dataset and the edition it opens in. On a touch screen the first tap picks a
  layer and the second opens it. An *Antarctica | Greenland* switch changes the stack.
  `scripts/build_home_data_tower.py` draws the layer images from the explorer's own packages
  and in its own colour scales, which a test holds to the explorer's; the stack is a 2D
  canvas, `js/3d-ice-data-tower.js` with its geometry in `js/3d-ice-data-tower-geometry.js`,
  loaded only once the section nears the screen. Without the script the layers stay a list of
  links. The compatibility bundle carries both modules.
- Explorer views for the tower's layers (`?preset=`): the ice surface, the observed
  elevation change and sea ice, the 2300 projection, ice-shelf basal melt, basal friction,
  the bed, the ice-free rebound and the grounding line, and for Greenland its basins. A view
  can now open on the observed elevation change or the sea ice.

### Changed

- The home pages are rebuilt in the editorial manner of yuwang.blog, in the same sea-ice
  colours: open sections under hairline rules, letter-spaced eyebrows, Playfair Display
  headings and flat surfaces. In a 1440 × 900 window the English page is 4,610 px tall
  against 9,146 px, and 7,377 px against 18,577 px on a phone; its visible text is down from
  about 1,970 words to 810.
  - The hero holds the page title under the logo, a one-line lead, the two ways in and a
    meta line, beside the live explorer; the header keeps only the top bar.
  - *Editions* and *Datasets* become one section, *Explore*: the data tower, then the two
    editions as its doors. A key says what the tower's Public and Research tags mean, the
    edition cards wear the same tags, and a card under the pointer or in focus shows its
    edition in the stack: the public one fades the six Antarctic layers only the research
    edition has. The cards keep three or four short points each, and the comparison table,
    with a row for the observed records, stays folded under them.
  - *Latest updates* shows the three newest updates, up to the grounding line, and *All
    updates* opens a drawer from the right edge with every one of them, newest first, back
    to August 2026. It is a modal `<dialog>`: Escape, its close button or a click beside it
    closes it and gives focus back, and an address ending in `#all-updates` opens it.
    Without the script the link still reaches the list, shown in place.
  - *Key Features* is gone.
  - *Source data* lists one line per dataset, with its paper or data beside it, in eight
    groups by what they show (terrain, ice flow, beneath the ice, ocean and sea ice, change
    and the future, rebound, basins, places): 22 lines in place of two columns of 42 titles.
    Every source the explorer cites is still linked, and the credits the data ask for
    (ITS_LIVE, Copernicus Marine, COMNAP) still stand beside them.
  - The feedback section is the form and three lines beside it; the closing buttons are gone.
  - The data tower now sits within a screen of the hero, so it starts once the page has
    loaded, after the hero's live explorer.
  - The analytics keep counting entries from the tower and the edition cards as
    `home-data-tower` and `home-editions`: a part of a section can name itself with
    `data-entry-source`.
  - The footer's styles apply on 3d-ice.com only; yuwang.blog styles its own footer.
- Choosing *Basal melt* or *Thermal driving* now unticks *Ice base* as well as *Ice surface*,
  so the ice-shelf base colouring is seen without the ice base drawn over it. Setting the
  choice back to Off ticks each one again, unless the reader changed it in the meantime.
- The public edition's panel takes the research panel's look. The logo banner gives way to a
  two-row masthead, and the intro and what the explorer is built from move into its ⓘ menu.
  Antarctica and Greenland become two buttons. The four groups stay open, each legend sits
  under the layer that draws it, and *Reset view* joins the viewer's buttons. With nothing
  on, the panel is 979 px tall in a 1440 × 900 window, against 1,877 px in 0.4.0. Its copy
  and its explainers are unchanged.
- The research masthead gains a second row for the two switches, and the *Research* tag
  beside the wordmark goes, as the switch names the edition.
- The wordmark is solid in both words: *3D* in the accent colour, lighter on the dark
  theme, where the outlined *3D* was hard to read, and *ICE* in the text colour.
- `css/research-panel.css` becomes `css/panel.css`, which every explorer page loads, and the
  ⓘ menu and region buttons move from `js/research-panel.js` to `js/panel-masthead.js`.

### Fixed

- The ISMIP6 projection's flow lines no longer slow down below the glaciers that retreat. Late
  in the high-emission runs, the lower trunks of Thwaites and of the Siple Coast and Ronne-side
  streams turned blue, back to today's speed, just below ice that had sped up by about 3 km/yr.
  Where fewer than four of the eight models still had ice with a usable speed, the packages fell
  back on today's speed, and the few models left there are the ones that barely retreat. Such
  cells now take
  the change in speed of the ice that feeds them, carried down today's flow (MEaSUREs) from the
  cells upstream where at least four models remain: by 2300, 12.6 % of the ice under SSP5-8.5,
  13.1 % with ice-shelf collapse and 0.6 % under SSP1-2.6. The ice and the sea-level numbers are
  unchanged. `scripts/prepare_ismip6_projection.py` rebuilt the three packages.
- The ISMIP6 projection's published sea-level mean and range now convert each model's
  published loss of ice volume above flotation (`ivaf`, Seroussi & Pelle, 2024) at 362.5 Gt
  per mm, the freshwater equivalent that Seroussi et al. (2024) plot and that the packer
  applies to the projected geometry. They were the published `sle` scalar, which converts the
  same loss at each model's own seawater density and is 2.2-2.8 % lower, so the chart compared
  the geometry with the models on different footings. By 2300 the mean of the eight models is
  0.05 m under SSP1-2.6, 1.50 m under SSP5-8.5 and 2.49 m with ice-shelf collapse (it was 0.05,
  1.46 and 2.43 m), and the SSP5-8.5 models range from -0.09 to 4.10 m. The packages keep the
  `sle` mean as `series.sea_level_contribution_seawater_m`. Only their metadata changed; the
  public explainer now gives 2.5 m for ice-shelf collapse, and a test ties its three figures to
  the packages.

## [0.4.0] — 2026-11-01

Two observed records, ice-core sites and a rebuilt panel for the research edition, and
analytics that record 3d-ice.com again.

### Added

- Ice-core sites in *Places & Geographic Features* (research edition): 35 Antarctic and 19
  Greenland drilling sites, from Vostok, EPICA Dome C, WAIS Divide and Beyond EPICA – Little
  Dome C to Camp Century, GRIP, GISP2, NorthGRIP, NEEM and EastGRIP, plus intermediate,
  shallow and blue-ice sites. *Show ice-core sites* draws them as rings, with labels stacked
  above any station at the same place, and place search finds them by name or core ID. A
  site's card gives its project, drilling years, core depth (and whether it reached the bed),
  the span of its continuous record (for a blue-ice site, its oldest dated ice), surface
  elevation and position, and links the publication of the core.
  - The source of record is `scripts/data/ice_core_sites.json`, compiled from the publication
    of each core. Every position comes from two independent sources and was checked against
    the NOAA NCEI ice-core archive and Davidge, Brooks & Mah (2022, Zenodo, CC BY 4.0); both
    hold errors that the table's notes record, such as positive western longitudes and a
    Dome Fuji 25 km off. Sites that could not be checked, or were never drilled, are listed
    with the reason under `excluded`.
  - `scripts/prepare_ice_cores.py` writes `antarctica_ice_cores.json` and
    `greenland_ice_cores.json`, and refuses a site whose sources disagree by more than 5 km.
    A test checks that every site lies on BedMachine ice within 350 m of its own elevation.
  - The details card and its text move to `static/tools/js/polar-feature-details.js`.
- A click on a place marker or its label, in either edition, opens that place's card
  without moving the camera; before, only a search result did.
- Observed elevation change in the research edition: CPOM's record of Antarctic surface
  elevation change from multi-mission radar altimetry (ERS-2, Envisat, CryoSat-2; product
  version 1.0, CC BY 4.0; Shepherd et al., 2019), drawn as a colour on today's ice surface
  under *Interactive Scenarios*.
  - *Change since 1995* plays the 81 cumulative 140-day epochs from 1995 to 2026 on the
    Balanced dataset. Its readout quotes CPOM's own mass change for the ice sheet and the IMBIE
    regions, and the sea-level equivalent.
  - *Rate, 1995–2026* shows the linear trend on the Balanced and HD datasets.
  - Changes within twice their uncertainty are faded, and the fade can be switched off. The
    polar cap that CPOM extrapolates is always faded.
  - A basin chart: clicking the ice, or the basin list, picks one of CPOM's 18 IMBIE drainage
    basins or a region. The map outlines it, and a chart plots its mass change since 1995 with
    its 1σ band; the readout and the Data Snapshot add its total.
  - `scripts/prepare_cpom_land_ice.py` writes the three packages (`cpom_antarctica_dhdt_480`,
    `_741`, `cpom_antarctica_dh_480`); the public edition does not offer the layer yet.
- Observed sea ice in the research edition, around Antarctica and Greenland: the NOAA/NSIDC
  climate data record of monthly sea-ice concentration from passive microwave radiometers
  (G02202 Version 6; Meier et al., 2026), every month from November 1978 to September 2026,
  drawn on the sea surface under *Interactive Scenarios*.
  - A month slider shows the seasons and a year slider the same month across the years; Play
    runs the record month by month. December 1987, January 1988 and, in the Arctic, July 1984
    have no data and say so.
  - The readout quotes the extent of the whole Arctic or Southern Ocean from the same record,
    its departure from the month's 1981–2010 average and its rank among the years. A chart
    plots the month's extent in every year with its least-squares trend.
  - An orange line marks the month's 1981–2010 median ice edge; it can be switched off.
  - `scripts/prepare_nsidc_sea_ice.py` writes `nsidc_sea_ice_antarctica` (24 MB) and
    `nsidc_sea_ice_greenland` (2 MB); the public edition does not offer the layer yet.
- A cookieless GoatCounter count (yuwang.goatcounter.com) beside Google Analytics, as an
  independent check on it. It loads GoatCounter's count.js v5, pinned by its published
  Subresource Integrity hash.
- GoatCounter events for the guided tour and the ways into each edition. `tour-start`
  counts a tour opened afresh, from a launcher or a `tour=` address, but not one resumed
  after closing; `tour-complete` counts a finished tour, ended with Finish or a choice of
  region. A click into the public or research edition counts as
  `open-<edition>-edition:<from>`, where `<from>` is the other edition or the home page
  section that holds the link, such as `home-hero` or `home-editions`. A link within an
  edition, such as its language switch, is not an entry. Pages report events through
  `window.__3dIceAnalytics.event()`, which sends them on 3d-ice.com only.

### Changed

- The research edition's panel is rebuilt as one column of collapsible groups: Scene, Ice
  flow, Beneath the ice, Ocean and ice shelves, Change over time, Places and labels, Display,
  and Data and sources (`docs/research-panel-redesign.md`, phases 1 and 2). In a 1440 × 900
  window it is 945 px tall with nothing switched on and 1,515 px with the projection on,
  against 2,135 and 3,849 px before. The public edition is unchanged.
  - A one-row masthead (the 3D ICE wordmark, a Research tag, the language switch and an ⓘ
    menu holding the region's introduction and the guided tour) replaces the logo image,
    which the page no longer fetches.
  - Region is a two-way switch, and the dataset picker splits into Terrain (BedMachine v4 or
    Bedmap3; BedMachine v6 or QRF 2025) and Grid (10 or 4 km; 3 or 1 km). The place search
    and its card sit above the groups, so a closed group never hides them.
  - Scene, Ice flow and Change over time start open. A group otherwise opens as the reader
    last left it, opens by itself when a layer in it is switched on, and counts the layers
    on in it.
  - Each legend sits under the layer that draws it, with its unit in its caption, so no tick
    row wraps.
  - A layer the terrain lacks keeps its row, switched off, and says why: "Antarctica only",
    "BedMachine v4 only", "BedMachine v4 10 km only". Before, Greenland hid some of these
    rows and greyed out others without a reason.
  - Labels drop "Show": *Surface speed*, *Flowlines*, *Ice-core sites*.
  - Reset view joins the viewer's buttons, the panel's second fullscreen button goes, and
    the projection's own flowline switch gives way to Ice flow → Flowlines. Until a flowline
    is picked, one line says how to pick one, in place of a 220–330 px placeholder.
  - The bed and the ice-shelf base take one colouring each: *Colour the bed by* Elevation,
    Basal friction or Effective pressure, and *Ice-shelf base* Off, Basal melt or Thermal
    driving. Off shows the ice surface again where melt or thermal driving hid it, and so
    does a time feature that clears the ice-shelf base.
  - *Change over time* shows one feature at a time, from *Present day*, so the observed
    elevation change and the observed sea ice no longer show together. A feature switches off
    the layers drawn against today's ice or bed that it replaces, says so on their rows, and
    puts them back, with the sea plane and flowlines as they were, when the reader returns to
    the present day or moves straight to another feature. Switching one of those layers on
    ends the feature instead, and nothing else comes back. For the rebound that now holds for
    every layer it replaces, not only basal friction and effective pressure.
  - Each record's longer notes wait in an *About* box under its controls.
  - *Data and sources* lists the terrain and the layers on screen, with *Show all N datasets*.
  - The view presets move to `static/tools/js/view-presets.js`, where a test holds every view
    and every tour stop to the one-of choices.

### Fixed

- Google Analytics records 3d-ice.com again. Since mid-April 2026 the site had loaded
  `gtag/js?id=G-YGK0V9S67F`, which Google answers with a 404, because the 3D ICE stream had
  been attached as a second destination to yuwang.blog's Google tag instead of getting one
  of its own. No 3d-ice.com visit was recorded in that time, and the 3D ICE property
  received yuwang.blog's traffic. The stream now has its own tag, GT-WPQPVBWP, which the
  site loads.
- Analytics count only visits to 3d-ice.com. Every page used to carry its own copy of the
  Google tag, which loaded wherever the page was served: local previews, test runs and the
  copy of the explorer that yuwang.blog serves from the compatibility bundle. The pages now
  load `js/3d-ice-analytics.js`, which loads trackers only on 3d-ice.com and only in a
  top-level window, so the explorer in the home page's showcase iframe still adds no page
  view. The script defines `gtag` on every host, so the pages' own events (outbound clicks
  and `page_not_found`) still queue. The `cookie_flags` setting now comes before `config`
  rather than after it. The compatibility bundle carries the new script.

## [0.3.1] — 2026-10-22

Corrections from a pre-announcement audit of 0.3.0.

### Fixed

- The Antarctic ocean streamlines now follow the modelled currents. Version 0.3.0 rotated
  WAOM2's native velocity components by the ROMS grid angle, which on WAOM2's
  EPSG:3031-aligned grid equals the longitude, and then stepped the streamlines with those
  east/north components as if they were x/y: every traced vector was turned by the local
  longitude, so the Antarctic Circumpolar Current ran westward in the Pacific sector. The
  packer now rotates by the grid angle minus the longitude, the identity on WAOM2's grid. The
  combined package and its two components were rebuilt within the same segment budget (8,150
  longer streamlines, 1.5 million segments), and a test checks that the circumpolar current
  flows east in every well-sampled sector. The two unused seeding variants (`..._yr5_annual`
  and `..._cavity_margin50km`) were removed rather than rebuilt. The home page's Southern
  Ocean preview and Figure 1(a) of the paper were re-rendered.
- The vertical exaggeration labels show the true factor. Terrain is drawn 13.7 times taller
  than horizontal distances before the slider multiplies it, so the public edition's default
  is 66× and the research edition's 55×, and the tour no longer says the heights are
  stretched "about five times" or that 1× shows true proportions.
- The subglacial channel layer keeps channels whatever their direction. GlaDS discharge is
  signed by the orientation of each mesh edge, and the packer kept only positive values, which
  dropped 35–42 % of the channel network. It now filters and reduces on the magnitude, and the
  hydrology packages and their Bedmap3 copies were rebuilt: 9,068 channel edges at 10 km and
  29,793 at 4 km, from 5,898 and 17,238. The default minimum discharge now matches the
  packages (0.001 m³/s).
- Sea-level equivalents are converted at freshwater density, as Gregory et al. (2019) define
  them: 58.1 m for Antarctica on BedMachine v4 and 7.46 m for Greenland, instead of 56.5 m and
  7.26 m at seawater density. The research edition's notes now compare them with 57.9 ± 0.9 m
  for BedMachine Antarctica v1 (Morlighem et al. 2020) and 7.42 ± 0.05 m of ice above
  flotation for BedMachine Greenland v3 (Morlighem et al. 2017), rather than attributing the
  first to version 4 and calling the second a total-volume figure.
- The idealised regional-flexure note had the forebulge backwards: when the ice is removed,
  the bulge it had raised beyond the margin subsides.
- The Data Snapshot's mean ice thickness and ice-speed statistics cover ice-covered cells only.
  Antarctica reads 1,940 m and a median speed of 7 m/yr rather than 590 m and 0 m/yr, and
  Greenland's maximum speed is its fastest ice rather than a fjord pixel. Until the velocity
  layer has been built, the speed statistics read "Available on demand".
- The effective-pressure and channel-discharge legends place their labels at their values,
  mark the saturated top of each scale with ≥, and say that over-pressurised bed (N < 0) is
  not drawn. Unit labels read MPa and m³/s.
- Public copy. Antarctica's ice covers about 14 million km² (areas are now corrected for the
  map's scale factor), the ice resting on land is on average more than 2 km thick, most rather
  than almost all of West Antarctica rests on bed below sea level, nearly two-thirds of the
  grounded ice moves less than 10 m a year, the full rebound takes tens of thousands of years,
  and the bedrock below sea level under the ice is buried by ice rather than water.
- On phones and other narrow screens, both editions open on the whole ice sheet instead of a
  cropped close-up.
- Subglacial hydrology is drawn only beneath grounded ice. Effective pressure was also drawn
  on 522 floating and 359 ice-free cells of the 10 km grid, on the sea floor beneath the
  shelves and on bare rock, and channel ribbons ran on past the grounding line; a channel now
  ends half-way between its last grounded cell and the next, where the grounded ice ends.
- No ocean streamline runs inside an ice shelf: segment ends in a cavity must lie below
  today's ice base as well as above the bed. About 2,000 of 59,000 sub-shelf segments did not.
- The ice over Lake Vostok stays on its lake. BedMachine's bed there is the lake floor, so
  switching the projection on dropped the ice surface by 246 m (median; up to 837 m) with no
  change shown, and the rebound scenario did the same.
- During a partial rebound, grounded marine ice that has thinned enough to float lifts off
  its bed, as floating ice already did, instead of staying pinned far below the sea surface.
- The projection's "Grounded ice on the map" readout uses scale-corrected cell areas, 12.28
  rather than 12.01 million km² for Antarctica in 2015, as the rebound statistics do.
- The RISE source line counts the ice-shelf cells of the package in view (95,490 at 4 km),
  rather than always 15,269.
- The Chinese Data Snapshot is in Chinese: grid spacing, projection, ranges, medians, counts
  and years. Its coordinates name their axes and projection, for example
  "x = 977 km, y = 783 km (EPSG:3031)", in both languages.
- Chinese terminology: 地壳均衡 throughout, 格陵兰冰盖 rather than 冰原, 冰层不透明度 for the
  ice-opacity slider, and 冰流 kept for ice streams, with the flow of ice now 冰的流动 and its
  speed 冰速.
- The projection readout and chart say "Sea-level change from Antarctica", as the tour card
  does, since the value can be negative.
- The home pages describe the Southern Ocean preview as annual-mean circulation, not
  "ever-changing", and the Greenland one as currents on the shelf and offshore, not in deep
  fjords, which the 6 km Copernicus grid does not resolve.
- The ocean legend, the public explainer and the Data Snapshot say what the streamlines'
  four depth bands are: where they were seeded, at 3–18 %, 18–40 %, 40–70 % and 70–95 % of
  the local water depth.

### Changed

- Data credits. A Data Snapshot line can credit a data set and its article together. The
  explorer and the home pages now link the AISEFI and GrISEFI basal shear stress data sets
  (CC BY 4.0) under their titles, the RISE data (Australian Antarctic Data Centre) and the
  GlaDS data beside their articles, the Paxman et al. (2022) article and the grid files v3
  each under its own label, and the Greenland basins (Mouginot & Rignot, 2019), which the
  explorer did not credit before. The Antarctic basins are named as the MEaSUREs Antarctic
  Boundaries v2 refined basins, not "IMBIE", and the Greenland velocity as the ITS_LIVE V02.1
  summary mosaic (2014–2024), with the credit ITS_LIVE asks for.
- The JOSS paper cites the BedMachine Antarctica v4, BedMachine Greenland v6, NSIDC-0754,
  Bedmap3 and RISE data sets beside their articles, Payne et al. (2021) for the CMIP6 forcing,
  and renders every reference correctly in the journal's style (preprints marked, name
  particles in front, data sets with their publishers).
- On phones, the collapsed control drawer's button says what the drawer holds ("Layers and
  places") and opens it; it reads "Done" only while the drawer is open. Tour text that runs on
  below the card's edge fades out there.
- The README describes Bedmap3's overlays as nearest-cell copies of the BedMachine-aligned
  packages and gives the map scale factor's effect correctly (a nominal cell covers about
  5.7 % more ground at the pole and 8 % less at 60°S). It notes that BedMachine Greenland v7
  was released in October 2026; 3D ICE still uses v6. The stale v0.1 README PDF was removed.

- Phones, small windows and Save-Data connections load a light Antarctic ocean package (12 MB
  rather than 62 MB), and there the research edition no longer fetches the ocean package in
  the background.
- `DATA_LICENSES.md` lists the licence or terms of every data package and colour table (the
  cmocean maps under the MIT License, GMT's relief table under the LGPL). The MIT License covers
  the code and scripts only, as the README and the home pages' footers now say. The Copernicus
  Marine credit ("Generated using E.U. Copernicus Marine Service Information") and product
  DOI, COMNAP's educational and non-commercial term, and the permission under which the WAOM2
  streamlines are redistributed are stated where the data are credited; the paper's
  acknowledgements carry the Copernicus Marine sentence.
- The home pages present the 2300 projections in both edition cards, the comparison table,
  the structured data and a dated update, and describe the subglacial layer as modelled. The
  link-preview image is a clean capture without interface overlays, and the Chinese public
  page has a Chinese social description.
- The E2E suite blocks Google Analytics, so test runs no longer count as visits.

## [0.3.0] — 2026-10-06

### Added

- Ice-sheet projections to 2300 in both editions. A year slider and Play button morph the
  Antarctic ice from 2015 to 2300 under three ISMIP6 scenarios with UKESM1-0-LL forcing: low
  emissions (SSP1-2.6, `expAE10`), high emissions (SSP5-8.5, `expAE05`) and high emissions with
  ice-shelf collapse (`expAE14`). Each is the equal-weight mean change of the eight ice sheet
  models that ran all three (Seroussi et al. 2024; model output CC BY 4.0), applied to today's
  BedMachine v4 ice, so the first frame is the ice already on screen. Thinning is scaled to
  BedMachine's thickness so that each cell keeps the share of ice the models keep, which spares
  the ice shelves the holes that adding the change outright would leave. The ice is coloured by
  its thickness change, a readout and chart give the models' mean sea-level contribution with
  their range, and the ice flowlines stay on, ride the projected surface and speed up and
  brighten with the mean change in ice speed. They come on with the projection and go off
  with it unless changed by hand, and a switch in the projection's controls shows or hides
  them. The packages and the two scripts that build them
  next to the 2D archive on an HPC system are in the repository (`docs/data-pipeline.md`).

- A public edition of the explorer at `/explore/` and `/zh/explore/`, for visitors,
  classrooms and outreach stands. It offers each region's default terrain, see-through ice,
  vertical exaggeration, place search, animated ice flowlines coloured by speed, ocean
  currents under a single toggle, sea level and the published ice-free rebound. It adds a
  nine-stop guided tour, with camera flights, layer changes and animated sliders, and a
  plain-language explainer, with sources, beside every layer. One stop plays Antarctica's
  future under high emissions (`expAE05`) from 2015 to 2300, its card reading out the year
  and the sea-level change from Antarctica as they pass, and the last stop ends the tour in
  Antarctica or Greenland, whichever the visitor picks to explore first. `?tour=1` or
  `?tour=<stop id>` opens the tour on load. On desktop the tour plays in the side panel
  next to the view; on phones the card floats over the viewer and can be collapsed. The
  first time a visitor switches "Remove the ice" on, the ice melts away over three seconds,
  from today's ice to the fully rebounded land, instead of vanishing at once.
- Edition profiles (`static/tools/js/editions.js`). Every explorer page runs the same
  runtime, and `<html data-edition>` decides which datasets and layers it offers. A
  restricted layer also loses its package URLs, so the public pages never fetch a
  research-only package. Controls a page leaves out are replaced by detached stand-ins in a
  fixed state, so no preset can switch those layers on.
- Camera flights and geographic framing in the runtime: an eased flight between poses that
  any camera input cancels, and a pose that frames a disc of a given diameter around a
  latitude and longitude in the part of the viewer the page leaves uncovered. Browser
  EPSG:3031 and EPSG:3413 projections (`static/tools/js/polar-projection.js`) reproduce
  every stored position in the place catalogues.
- Unit tests for the profiles, the projections, the tour logic and the copy, and browser
  tests for the public edition.
- The compatibility bundle carries the public edition and the Chinese research page, the home
  page's stylesheets, script and typefaces, and the two home pages under `home/`, so a host
  that mounts it at its site root serves both editions at 3d-ice.com's paths. yuwang.blog now
  builds its 3D ICE page from the bundled home pages instead of keeping a hand-made copy. The
  language switcher knows that copy's addresses (`/tools/3d-ice/`, `/zh/tools/3d-ice/`), and
  `tests/test_site_embed.py` pins what the copy relies on. The bundle manifest's `files` now
  lists paths from the bundle root (`tools/css/explorer.css`), not from `tools/`.
- The published total isostatic response of Paxman, Austermann & Hollyday (2022), grids v3
  (NSF Arctic Data Center, doi:10.18739/A22Z12R8C, CC BY 4.0), as the isostatic-rebound
  layer's default Earth response: laterally variable elastic thickness, the post-LGM
  disequilibrium still to come, and water loading under a sea surface raised by both ice
  sheets' meltwater plus the residual geoid change. Six `*_isostatic_response_*` packages,
  one per BedMachine Antarctica v4, Bedmap3 and BedMachine Greenland v6 terrain package,
  sampled at the terrain nodes by `scripts/prepare_isostatic_response.py`, which verifies
  each download's MD5 and the published identities `T = R − G` and
  `T = ice unloading + post-LGM + water loading`. The QRF Greenland terrain borrows the
  BedMachine v6 response and says so.
- `summarisePublishedResponse` in `static/tools/js/gia-rebound.js`, and a `--model
  paxman2022` default in `examples/isostatic-rebound.mjs`.
- `tests/js/gia-point-load.test.mjs`, which checks the flexural solver against the analytic
  point-load Kelvin-function solution (Brotchie & Silvester 1969): within 10⁻⁴ of the peak
  beyond half a flexural length, and within the grid's Nyquist truncation bound under the
  load. The 0.2.0 notes, the README and the paper cited this validation, but the test suite
  did not contain it.

### Changed

- The research pages' link to the guided tour is relative, so it opens the tour on whichever
  site serves the page; it used to send yuwang.blog's visitors to 3d-ice.com.
- The home pages are rebuilt around the two editions. The hero leads with the guided tour
  and a way into the research edition, both in the first screen of a laptop, and a new "Two
  ways to explore" section introduces each edition, with a folded comparison table. Every
  preview names the editions that offer it and opens in one of them. The update cards
  announce the public edition and describe the published rebound response. The research
  edition keeps its URL, features and behaviour, and the research pages link to the tour.
- The home pages are now readable HTML with one stylesheet and one script, in the typefaces
  the site already bundled (Space Grotesk and Playfair Display). Both are variable fonts, now
  declared with their weight ranges, so bold text is real rather than synthesised and six
  duplicate font files are gone. The 188 KB framework stylesheet, the Inter font and two
  scripts that did nothing are gone too. Preview videos load only when scrolled into view and
  stay on their posters with reduced motion or Data Saver. The page has a skip link, in-page
  navigation, a visible focus ring on every control, including the preview videos, and text
  and buttons at 4.5:1 contrast or better. The 404 page uses the same typefaces, and its
  explorer button opens the public edition.
- The ELRA and Airy responses are labelled idealised what-ifs; the sea-level datum slider
  applies to them only. The worked example's headline figure is now 2.94 million km² of
  newly emergent Antarctic bed (relative to the ice-free sea surface) instead of the
  3.19 million km² ELRA gives at today's datum.
- The ice and ocean flow animation is quieter: particles are about half the size, sparser,
  tinted by the line colour rather than near-white, and travel roughly half as fast; the
  pulse along each line is dimmer.
- Sidebar order: the research pages gather "Show future projection (ISMIP6, to 2300)" and
  "Show ice-free isostatic rebound", the two interactive scenarios, in a section of their own
  (Interactive Scenarios) below View Controls, and "Animate ice & ocean flow" moves down beside
  "Wireframe mode".
- The JOSS paper describes the public edition and the ISMIP6 2300 projections, cites the
  ISMIP6 papers and datasets the ISMIP6 data terms ask for, acknowledges CMIP6, ESGF, ISMIP6
  and Ghub, and extends the AI-usage disclosure to October 2026. Figure 1(c) shows the
  projected ice in 2300 under high emissions instead of the idealised ice-free bed.

### Fixed

- The home pages' source list includes the Paxman et al. (2022) response, which the rebound
  layer shows by default, and a test keeps the list in step with the sources the explorer
  cites. Section labels are drawn small and in the accent colour as designed, rather than as
  body text, and the update cards no longer touch.
- A feedback message that fails to send no longer leaves the form stuck on "Sending..." with
  the message wiped: the form library's failure path threw before reporting the failure. The
  page works around it, shows the error and restores the message.
- The rebound caveats no longer attribute the Amundsen Sea Embayment's 41 mm/yr uplift to
  the Last Glacial Maximum; it is a response to recent ice loss over a weak mantle
  (Barletta et al. 2018). The "full equilibrium after 15–20 kyr" note now says that this
  is a property of the single ELRA relaxation time, and that full re-equilibration takes of
  order 100 kyr.
- `docs/data-pipeline.md` gave the ISMIP6 2300 archive on NCI Gadi as 17 TB; it is 8 TB.
  `docs/architecture.md` said the browser tests play the public tour in both locales; they
  walk it in English and check its Chinese copy.
- The paper no longer says that every data layer links to its source (Greenland's basin
  boundaries have no link) or that a URL parameter selects the terrain dataset (none does).
- The paper's PDF printed the citation of Paxman et al. (2022) and its grids as a broken
  parenthetical; it now reads "Paxman et al. (2022, 2026)".

## [0.2.0] — 2026-09-27

### Added

- Isostatic-rebound layer: the ice-free equilibrium bed under regional flexure (an elastic
  lithosphere over a relaxed asthenosphere) or local Airy isostasy, solved spectrally in a
  module worker from whichever terrain package is loaded and validated against the analytic
  point-load solution.
- Bedmap3 v1.0 as an Antarctic terrain alternative (10 km Balanced, 4 km HD), with its
  velocity, basal-friction and hydrology overlays re-gridded onto Bedmap3's native grid.
- Greenland QRF 2025 subglacial topography as a hybrid terrain alternative (3 km, 1 km).
- Places and geographic features: searchable research stations and place names for both
  regions, and refined drainage basins in search.
- Selectable flowline profiles showing ice surface, ice base and bed along each flowline.
- Chinese (zh-CN) explorer and landing page.
- `static/tools/js/data-contract.js`, the package decoder shared by the explorer page, the
  geometry worker and the tests, and a contract test that decodes every committed package
  and checks it against the statistics recorded when it was prepared.
- Documentation of the architecture, the data contract, the data pipeline (with a source
  for every upstream input) and two worked examples in `docs/`, and the runnable example
  `examples/isostatic-rebound.mjs`.
- A test that regenerates the six Bedmap3 overlay packages from the committed inputs and
  requires the payloads to match the committed ones byte for byte.
- JOSS paper draft by Yu Wang and Yucheng Lin, with matching `CITATION.cff` and
  `codemeta.json`, a contribution guide and a code of conduct.
- Landing-page light/dark toggle, latest-updates section and 404 page.

### Changed

- The English and Chinese explorer pages load one shared runtime,
  `static/tools/js/explorer-app.js`, and stylesheet, `static/tools/css/explorer.css`,
  instead of each carrying its own copy of the application.
- The geometry worker is now an ES module worker that imports the shared decoder. The
  explorer needs Chrome or Edge 89+, Firefox 114+ or Safari 15+.
- Terrain fields are decoded with the quantization their package declares rather than an
  assumed unit scale. Every shipped terrain package already used unit scale, so rendering
  is unchanged.
- Subglacial-hydrology packages record their quantization on the `effective_pressure` field
  as well as in the legacy package-level keys.
- 3d-ice.com is served independently of yuwang.blog, with its own analytics property.
- CI runs the JavaScript jobs on Node.js 24.

### Fixed

- Flow lights could be switched off by the normalised `flowGlow` flag.
- The geometry worker's decoder could not read multi-byte fields stored at unaligned
  offsets; it now uses the page's decoder, which can.
- The browser test suite deadlocked once the static server's log filled an undrained pipe.
- Broken source links: the WAOM v1.0 paper in the ocean-current package metadata, and the
  two basal-friction preprints in the explorer, the landing pages and the README.

## [0.1.2] — 2026-03-21

### Changed

- The desktop showcase no longer orbits automatically.
- Site metadata for the 3d-ice.com domain.

## [0.1.1] — 2026-03-21

### Added

- Standalone GitHub Pages site with its own landing page, and manual release publishing.

### Fixed

- Desktop interaction in the landing-page demo.

## [0.1.0] — 2026-03-21

First release as a standalone repository: the interactive explorer for Antarctica and
Greenland with BedMachine terrain, ice velocity, basal friction, Antarctic subglacial
hydrology, WAOM2 and Copernicus ocean streamlines, RISE ice-shelf basal melt and thermal
driving, and drainage-basin boundaries, together with the preparation scripts and the
compatibility-bundle release workflow.

[0.4.1]: https://github.com/yuwang115/3d-ice/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/yuwang115/3d-ice/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/yuwang115/3d-ice/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/yuwang115/3d-ice/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/yuwang115/3d-ice/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/yuwang115/3d-ice/releases/tag/v0.1.2
[0.1.1]: https://github.com/yuwang115/3d-ice/releases/tag/v0.1.1
[0.1.0]: https://github.com/yuwang115/3d-ice/releases/tag/v0.1.0
