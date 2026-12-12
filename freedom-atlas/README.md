# Where can I quit

A static page that estimates how long your savings would last if you stopped working, across 236 cities in 91 countries, in US dollars.

- `data/places.mjs`: the dataset (approximate 2024–25 figures). Edit it to add or correct cities and countries.
- `src/index.html`: the page template.
- `npm install && npm run build` writes `index.html` with the world map and data inlined.

`index.html` is self-contained, so you can deploy this folder to Vercel or any static host as it is.
