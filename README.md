# urban-tree-planting-quebec
Machine learning pipeline to identify and prioritize tree planting sites in Quebec City using aerial imagery and open geospatial data.

## Trained model

The trained U-Net (4 classes: tree, plantable, not plantable, water) is published in the [Releases](https://github.com/TheDawningLegend/urban-tree-planting-quebec/releases). Download `best.pt` into `data/models/` and run `python src/main.py` to detect on the map without training.

- `model-v2` (ResNet-50 encoder) is trained on the 2021 and 2025 Quebec City imagery and on Saguenay imagery labelled with the INSPQ canopy. It needs the code of this branch (`feature/model-v2`, or the `model-v2` tag).
- `model-v1` (ResNet-18 encoder) is trained on the 2021 Quebec City imagery only, and works with the code of `main`.

Both work on summer imagery at about 0.5 m. Tested on a city never trained on (Sherbrooke, July 2018), `model-v2` finds trees with an IoU of 0.86. They do not work on leaf-off (spring or late autumn) imagery, where they only find conifers.

## License

The code is under the MIT License (see [LICENSE](LICENSE)).

The model weights are under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) because they are trained on the CMQuébec land cover, which is published under that license: they can be shared and adapted with attribution, for non-commercial purposes only, and adaptations must keep the same license.

## Credits

The project uses the following open data. Each dataset keeps the license of its publisher.

| Data | Use | Source | License |
|---|---|---|---|
| Couverture matricielle des sols générée par intelligence artificielle (2021 and 2024), © Communauté métropolitaine de Québec | Training labels | [Données Québec](https://www.donneesquebec.ca/recherche/dataset/couverture-matricielle-des-sols-generee-par-intelligence-artificielle-cmquebec) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| Orthomosaïque 2021, 12 cm, © Communauté métropolitaine de Québec 2021 | Aerial imagery (model input) | [Imagerie orthorectifiée du Québec](https://www.donneesquebec.ca/recherche/dataset/imagerie-orthorectifiee-du-quebec), Gouvernement du Québec | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Imagerie aéroportée 2025, 20 cm (Québec) and orthomosaïque décennale 2020, 20 cm (Saguenay), © Gouvernement du Québec | Aerial imagery (training) | [Imagerie orthorectifiée du Québec](https://www.donneesquebec.ca/recherche/dataset/imagerie-orthorectifiee-du-quebec) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Orthomosaïque 2023, 20 cm, © Géomont, and inventaire écoforestier 2018, 20 cm (WMS), © Gouvernement du Québec (Sherbrooke) | Aerial imagery (test only) | [Imagerie orthorectifiée du Québec](https://www.donneesquebec.ca/recherche/dataset/imagerie-orthorectifiee-du-quebec) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Canopée des six RMR du Québec (2022), INSPQ | Tree labels outside Quebec City (Saguenay training, Sherbrooke test) | [Données Québec](https://www.donneesquebec.ca/recherche/dataset/canopee-des-six-rmr-du-quebec) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| OpenStreetMap, © OpenStreetMap contributors | Bare soil or gravel areas, to split the mineral surfaces of the land cover | [openstreetmap.org](https://www.openstreetmap.org/copyright) | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |
| Arrondissements, © Ville de Québec | City limits | [Données Québec](https://www.donneesquebec.ca/recherche/dataset/vque_2) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
