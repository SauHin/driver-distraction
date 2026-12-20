// The shared script of the pages of app/fleet.py.

// c0 safe driving is green. The 9 distracted classes have other colors, so the timeline shows each class.
const COLORS = ["#3fb950","#f04438","#f79009","#ec4899","#eaaa08","#2e90fa","#38bdf8","#b7791f","#a8a29e","#14b8a6"];

// The Indonesian names of the classes c0 to c9. The English names come from the server (ddd/live.py NAMES).
const NAMES_ID = ["mengemudi dengan aman", "mengetik, tangan kanan", "menelepon, tangan kanan", "mengetik, tangan kiri",
  "menelepon, tangan kiri", "mengatur radio", "minum", "meraih ke belakang", "merapikan rambut dan riasan",
  "berbicara dengan penumpang"];

// Two languages (decision D43). The page keeps the choice of the person in the browser.
function setLang(lang) {
  document.documentElement.dataset.lang = lang;
  if (document.documentElement.hasAttribute("data-bilingual")) document.documentElement.lang = lang;  // the monitor stays English
  localStorage.setItem("lang", lang);
  document.querySelectorAll("[data-set-lang]").forEach(b => b.setAttribute("aria-pressed", b.dataset.setLang === lang));
}
setLang(localStorage.getItem("lang") || (navigator.language.toLowerCase().startsWith("id") ? "id" : "en"));
document.addEventListener("DOMContentLoaded", () => setLang(document.documentElement.dataset.lang));
document.addEventListener("click", e => {
  const b = e.target.closest("[data-set-lang]");
  if (b) setLang(b.dataset.setLang);
});

// Text in both languages. CSS shows only the span of the selected language.
const both = (en, id) => `<span lang="en">${en}</span><span lang="id">${id}</span>`;
