(() => {
  if (/Macintosh|Mac OS X/.test(window.navigator.userAgent)) {
    document.documentElement.dataset.platform = 'macos';
  }
  const stored = localStorage.getItem('theme-preference');
  const theme = stored === 'light' || stored === 'dark'
    ? stored
    : window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  document.documentElement.dataset.theme = theme;
  document.querySelector('meta[name="theme-color"]').content = theme === 'dark' ? '#101722' : '#edf1f2';
})();
