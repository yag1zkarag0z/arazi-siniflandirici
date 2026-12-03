# Satellite Land Use Classifier

A land-cover explorer for Sentinel-2 imagery. Draw an area on the map, request a date, and view the satellite image and land-cover prediction. Compare two dates and download the predicted transitions as CSV or WGS84 GeoJSON. The browser also supports batch classification of uploaded images with EuroSAT.

## Run the map locally

Use Python 3.12 and Node.js 24. On Windows, run `Baslat_Harita.bat`. On other platforms, run these commands from the project directory.

```bash
python -m pip install -r requirements-map.txt
npm --prefix web ci
npm --prefix web run build
python -m uvicorn geo_api:app --host 127.0.0.1 --port 8784
```

Open [the local app](http://127.0.0.1:8784). Pick **İzmir Körfezi** and run an analysis, or turn on **İki tarihi karşılaştır** for the default 2021 and 2024 dates. Sentinel-2 requests need an internet connection. The model weights are bundled. API documentation is available at [the local API docs](http://127.0.0.1:8784/docs).

### How map analysis works

1. Earth Search looks for Sentinel-2 L2A acquisitions within ±15 days of the requested date. The app selects a nearby acquisition that covers at least half the area with usable pixels and shows its actual timestamp. Each result uses one acquisition tile. Cloudy areas and map selections that cross Sentinel tile boundaries can reduce coverage. Each side of a selection can be 150 m to 3.8 km.
2. Rasterio reads the selected windows, applies the stored scale and offset for each asset, and resamples RGB, near infrared and scene classification to a common Web Mercator grid. The grid is approximately 10 m at the selected latitude. The scene classification mask excludes clouds, shadows, missing data and other unselected scene classes.
3. The four-band U-Net predicts six land-cover classes. The EuroSAT option predicts one class per coarse tile. For two dates, the app counts class differences only where both dates have usable pixels. Hectares are approximate. The export records actual acquisition dates.

### Train and inspect the pixel model

```bash
python train_segmentation.py --epochs 13
python validate_change.py
```

Training uses ESA WorldCover 2021 map labels aligned with summer 2021 Sentinel-2 imagery. The chosen U-Net checkpoint uses geographically separate validation areas. The final checkpoint was trained on 20 areas, selected against 3 validation areas and evaluated on 5 held-out areas in Türkiye. Two planned areas were skipped due to source timeouts. The Türkiye set yielded **0.408 mean IoU** and **62.2% pixel accuracy** against the reference map. Built-up areas scored 0.729 IoU and cropland scored 0.059. See [the training report](artifacts/land_cover_report.json) for the other classes, sample counts, scene IDs and split details.

The evaluation measures agreement with another satellite-derived map. A class difference can also come from seasons or prediction errors. In three spot-check windows around the August 2021 Evia wildfire, the model returned class differences for 87–94% of the common clear pixels inside the Copernicus EMS fire perimeter and 66–84% outside it. The high rate outside the perimeter limits how specifically the output identifies this event. See [the spot-check report](artifacts/change_spot_check.json) and [Copernicus EMS activation EMSR527](https://mapping.emergency.copernicus.eu/activations/EMSR527/).

### Deploy

For a single service, build the container from this directory and expose the app port. The container listens on port 80 by default and honors `PORT` when the hosting service sets it.

```bash
docker build -t land-cover-explorer .
docker run --rm -p 8784:80 land-cover-explorer
```

For a single public link, connect the Git repository to [Render as a Docker Web Service](https://render.com/docs/docker). Keep the repository root and the default `Dockerfile` path. Leave Docker Command blank so Render uses the command in the image. Use `/api/health` as the health check path.

[Vercel Container Runtime](https://vercel.com/docs/functions/runtimes/container) can also build the full app in beta. Import the repository root and select **Container**. The container default matches Vercel's default port 80. Vercel Functions payload and runtime limits apply to the analysis API.

For a split deployment, run `geo_api:app` on a Python or container host. Set `MAP_UI_ORIGINS` on the backend to the deployed frontend origin. In Vercel import from `web` and set the frontend build variable `VITE_ANALYSIS_API_URL` to the HTTPS backend origin.

To publish just the photo classification demo with [Vercel Drop](https://vercel.com/drop), run `npm --prefix web run build -- --mode upload --outDir dist-upload` and choose the generated `web/dist-upload` folder. Its root page opens the classifier and all examples run in the browser.

The browser basemap follows the [OpenStreetMap tile policy](https://operations.osmfoundation.org/policies/tiles/). To use another tile provider, set `VITE_BASEMAP_TILES` and `VITE_BASEMAP_ATTRIBUTION` before building.

## Run the original Streamlit demo

Use Python 3.12 on Windows or Linux. The dependencies install the CPU build of PyTorch.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, `Baslat.bat` sets up the environment and starts the demo. For Streamlit Community Cloud, use `app.py` as the entry point with Python 3.12. The bundled checkpoint contains the weights, metrics, and demo images. The app starts without the full training archive.

## Browser version

The React app in `web/` processes up to 20 images at a time. ONNX Runtime Web runs inference on the user's device. Upload a near-square overhead satellite chip with one dominant cover type, ideally covering approximately 640 m at Sentinel-2 scale. The browser takes the center square and resizes it to 64 × 64. The CSV includes the three highest class scores and marks low-scoring results as uncertain.

```bash
cd web
npm ci
npm run dev
```

For frontend development, leave the API running on port 8784. Vite proxies requests to `/api` to the local backend. The Vite build output is `dist`.

To regenerate the ONNX model and its example assets, install `onnx==1.20.0` and `onnxruntime==1.24.2` in the Python environment and run `python onnx_aktar.py` from the project root. The export checks the ONNX outputs against PyTorch on every bundled test example.

## Training and evaluation

- The 27,000 EuroSAT tiles are split by longitude into 16,200 training, 5,400 validation, and 5,400 test images. The longitude cutoffs are approximately 10.474660°E and 17.409721°E.
- The residual CNN takes scaled RGB values and trains with flips, rotations, small crops, and color or contrast shifts.
- Checkpoint selection uses geographically separate validation tiles. The original CNN scored 78.9% accuracy and 0.751 macro F1 on the 5,400 eastern test tiles. The upload model report compares both versions on the original tiles and on a controlled downsampling and color shift.
- A [temperature scaling step](https://proceedings.mlr.press/v70/guo17a.html) fits class scores on validation tiles. The rule that marks low-scoring predictions as uncertain uses the same split. The upload check also fits a logistic regression on the model's features to distinguish EuroSAT tiles from natural photos. It uses separate groups of [CIFAR-10](https://cave.cs.toronto.edu/kriz/cifar.html) examples for fitting and testing. Coverage and rejection results describe these benchmarks. Crop size, viewing angle, and color rendering can still affect an uploaded image.

The updated model reached **87.1% accuracy and 0.830 macro F1** on the same 5,400 eastern test tiles. It reached 37.7% accuracy on the downsampled and color-shifted copy of that test set. The old classifier reached 26.4% on the same stress test. The upload check flagged 960 of 1,000 held-out CIFAR-10 images and passed 99.7% of the original EuroSAT test chips. See [the upload evaluation report](artifacts/upload_model_report.json) for the complete results and thresholds.

The small Türkiye spot check uses coarsely labeled forest, water and cropland groups from ESA WorldCover. Five chips met the reference purity rule in the cached scenes. The original CNN matched the broad reference group on two chips and the updated model matched on four.

Download [EuroSAT RGB](https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1) and the [CIFAR-10 binary archive](https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz) to run training and calibration from the project directory.

```bash
python egit.py path/to/EuroSAT_RGB.zip --epochs 20 --output data/residual.pt
python degerlendir_yukleme.py path/to/EuroSAT_RGB.zip data/residual.pt artifacts/eurosat_cnn.pt --cifar path/to/cifar-10-binary.tar.gz --report artifacts/upload_model_report.json
python onnx_aktar.py
```

The repository includes the split lists. To reproduce them, download the [EuroSAT coordinate index](https://github.com/pappoja/eurosat/blob/main/data/csv_data/dataset_index.csv) and run `python bolmeleri_hazirla.py path/to/dataset_index.csv`. Image identifiers and longitudes are used to build those lists.

## Data credit

Patrick Helber, Benjamin Bischke, Andreas Dengel, and Damian Borth. [EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification](https://doi.org/10.1109/JSTARS.2019.2918242), 2019. The training archive and bundled example tiles use the [EuroSAT data license](EUROSAT-DATA-LICENSE.txt).

The app contains modified Copernicus Sentinel-2 data accessed through [Element 84 Earth Search](https://element84.com/earth-search/). The land-cover model uses [ESA WorldCover 2021 v200](https://doi.org/10.5281/zenodo.7254221) by Zanaga et al., licensed under CC BY 4.0. © ESA WorldCover project 2021. Contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium.
