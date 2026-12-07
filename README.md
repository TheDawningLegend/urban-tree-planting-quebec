# urban-tree-planting-quebec
Machine learning pipeline to identify and prioritize tree planting sites in Quebec City using aerial imagery and open geospatial data.

## Trained model

The trained U-Net (ResNet-18 encoder, 4 classes: tree, plantable, not plantable, water) is published in the [Releases](https://github.com/TheDawningLegend/urban-tree-planting-quebec/releases). Download `best.pt` into `data/models/` and run `python src/main.py` to detect on the map without training.

The model was trained on the 2021 Quebec City imagery resampled to 0.5 m and is not expected to work as well on other imagery, resolutions or regions.

## License

The code is under the MIT License (see [LICENSE](LICENSE)).

The model weights are under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) because they are trained on the CMQuébec land cover, which is published under that license: they can be shared and adapted with attribution, for non-commercial purposes only, and adaptations must keep the same license.

## Credits

The project uses the following open data. Each dataset keeps the license of its publisher.

| Data | Use | Source | License |
|---|---|---|---|
| Couverture matricielle des sols générée par intelligence artificielle (2021), © Communauté métropolitaine de Québec | Training labels | [Données Québec](https://www.donneesquebec.ca/recherche/dataset/couverture-matricielle-des-sols-generee-par-intelligence-artificielle-cmquebec) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| Orthomosaïque 2021, 12 cm, © Communauté métropolitaine de Québec 2021 | Aerial imagery (model input) | [Imagerie orthorectifiée du Québec](https://www.donneesquebec.ca/recherche/dataset/imagerie-orthorectifiee-du-quebec), Gouvernement du Québec | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Canopée des six RMR du Québec (2022), INSPQ | Selection of the canopy tiles | [Données Québec](https://www.donneesquebec.ca/recherche/dataset/canopee-des-six-rmr-du-quebec) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Arrondissements, © Ville de Québec | City limits | [Données Québec](https://www.donneesquebec.ca/recherche/dataset/vque_2) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
