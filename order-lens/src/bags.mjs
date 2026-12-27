// Small original illustrations. Only constant paths and fills enter this markup.
const shapes = [
  [
    '#3557d5',
    '#e6ecff',
    'M102 139V81Q102 40 149 40H174Q218 40 218 81V139Q218 155 203 155H118Q102 155 102 139Z',
    'M144 44V36Q144 20 160 20T176 36V44',
    'M103 85Q104 52 138 52H169Q199 52 200 84V154 M106 94H194 M113 101V133Q113 142 124 142H181Q191 142 191 131V101 M180 94V105',
  ],
  [
    '#ea942f',
    '#fff0d9',
    'M90 67H230L216 154H104Z',
    'M131 78V51C131 5 189 5 189 51V78',
    'M94 77H226M130 80V155M190 80V155M134 103H186V139H134Z',
  ],
  [
    '#527c62',
    '#e1f2e8',
    'M68 135L78 85Q81 69 99 69H220Q241 69 242 85L252 135Q254 151 236 151H85Q66 151 68 135Z',
    'M130 85V63C130 20 190 20 190 63V85',
    'M78 89H242M124 72V150M196 72V150M100 77L93 150M218 77L225 150M134 113H186V142H134Z',
  ],
];
export function drawBag(index) {
  const [fill, bg, outline, handle, seams] = shapes[index];
  const y = index === 0 ? 68 : 90;
  document.getElementById('art').style.background = bg;
  document.getElementById('bag').innerHTML =
    '<path d="' +
    handle +
    '" fill="none" stroke="#162845" stroke-width="9"/>' +
    '<path d="' +
    outline +
    '" fill="' +
    fill +
    '"/><path d="' +
    outline +
    '" fill="url(#fabric)"/>' +
    '<path d="' +
    seams +
    '" fill="none" stroke="#0d1c34" stroke-width="3.5" opacity=".49"/>' +
    '<rect x="148" y="' +
    y +
    '" rx="3" width="24" height="14" fill="#fff4dd"/>' +
    '<path d="M152 ' +
    (y + 10) +
    'l5-6 3 4 3-3 4 5z" fill="#162845"/>';
}
