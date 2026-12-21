// Reads the Musinsa product page open in the user's Chrome (DOM only: what the page shows; no API calls: those
// are refused). Run it in the page (Claude in Chrome javascript_tool, or later a browser extension); it leaves the
// JSON in window.__bodyscan and returns its length. Read it out in 900-character slices
// (window.__bodyscan.slice(a, b)) and save as products/m<id>/page.json for drape/product_build.py.
// Keeps: title, the size table (rows of cells), and the product's own images (gallery, and the brand's detail
// images); drops other products' thumbnails, Musinsa banners and promo content.
(async () => {
  const more = [...document.querySelectorAll('button')].find(b => /상품 정보 더보기/.test(b.innerText));
  if (more) more.click();
  // the measured-size table is drawn only after the 사이즈 tab is opened
  const tab = [...document.querySelectorAll('a,button')].find(b => b.innerText.trim() === '사이즈');
  if (tab) { tab.click(); await new Promise(r => setTimeout(r, 2000)); }
  for (let y = 0; y < document.body.scrollHeight; y += 700) { window.scrollTo(0, y); await new Promise(r => setTimeout(r, 150)); }
  window.scrollTo(0, 0);
  const id = (location.pathname.match(/products\/(\d+)/) || [])[1];
  const imgs = [...document.querySelectorAll('img')]
    .map(i => ({ src: (i.currentSrc || i.src || '').replace(/\?w=\d+$/, '').replace('/thumbnails/', '/'), w: i.naturalWidth, h: i.naturalHeight }))
    // a msscdn path with eight digits (a date) and then another number is another product's photo (the recommended items)
    .filter(o => o.src && (o.src.includes('/' + id + '/') ||
      (!/msscdn\.net\/.*\/\d{8}\/\d+\//.test(o.src) && o.w >= 600 && o.h >= 300 && !/msscdn\.net\/(images\/(goods_img|goodsdetail|brand|banner)|ocmp|cms)|musinsa\.com\/images|banner|logo|icon|\.svg/.test(o.src))));
  const tables = [...document.querySelectorAll('table')].map(t => [...t.querySelectorAll('tr')]
    .map(r => [...r.querySelectorAll('th,td')].map(c => c.innerText.trim().replace(/^\d+\n/, ''))));
  // the size names ("1 (M)", "2 (L)") are listed under 내 사이즈, outside the table, in the table's row order
  const txt = document.body.innerText, k = txt.indexOf('내 사이즈');
  const size_lines = k < 0 ? [] : txt.slice(k + 5, k + 400).split('\n').map(s => s.trim())
    .filter(s => s);
  // every line down to the table's first column ("1", "총장"): a pattern of names lost "S[090]" and "EXTRA LARGE"
  const head = size_lines.findIndex(s => /총장|기장/.test(s));
  const size_names = size_lines.slice(0, head < 0 ? 0 : head - (size_lines[head - 1] === '1' ? 1 : 0));
  window.__bodyscan = JSON.stringify({ id, url: location.href, title: document.title.replace(/ - 사이즈.*$/, ''), tables, size_names,
    images: [...new Map(imgs.map(o => [o.src, o])).values()].map(o => [o.src, o.w, o.h]) });
  return window.__bodyscan.length;
})()
