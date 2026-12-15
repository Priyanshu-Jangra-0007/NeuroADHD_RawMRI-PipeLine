(function () {
  var theme = "light";
  try {
    var saved = window.localStorage.getItem("neuroadhd_theme");
    if (saved === "dark" || saved === "light") {
      theme = saved;
    } else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
      theme = "dark";
    }
  } catch (err) {
    try {
      if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
        theme = "dark";
      }
    } catch (err2) {
      theme = "light";
    }
  }
  document.documentElement.setAttribute("data-theme", theme);
})();
