// Builds index.html: projects the world map and inlines the dataset into src/index.html.
import { readFileSync, writeFileSync } from 'node:fs';
import { geoEqualEarth, geoPath } from 'd3-geo';
import { feature } from 'topojson-client';
import { countries, cities } from './data/places.mjs';

const topo = JSON.parse(readFileSync(new URL('./node_modules/world-atlas/countries-110m.json', import.meta.url)));
const fc = feature(topo, topo.objects.countries);
fc.features = fc.features.filter(f => f.id !== '010'); // drop Antarctica

const W = 1000;
const proj = geoEqualEarth().fitWidth(W, fc);
const path = geoPath(proj).digits(1);
const [[, y0], [, y1]] = path.bounds(fc);
const H = Math.ceil(y1 - y0 + 4);
proj.translate([proj.translate()[0], proj.translate()[1] - y0 + 2]);

const known = new Set(countries.map(c => c[2]));
const land = fc.features.map(f => {
  const d = path(f);
  return d ? `<path d="${d}"${known.has(f.id) ? ` data-n="${f.id}"` : ''}/>` : '';
}).join('');

const C = cities.map(c => {
  const [x, y] = proj([c[3], c[2]]);
  return [...c, Math.round(x * 10) / 10, Math.round(y * 10) / 10];
});

const data = JSON.stringify({ countries, cities: C, w: W, h: H });
let html = readFileSync(new URL('./src/index.html', import.meta.url), 'utf8');
html = html.replace('/*DATA*/null', () => data).replace('<!--LAND-->', () => land).replaceAll('__VB__', `0 0 ${W} ${H}`);
writeFileSync(new URL('./index.html', import.meta.url), html);
console.log(`index.html: ${(html.length / 1024).toFixed(0)} KB, ${C.length} cities, ${countries.length} countries`);
