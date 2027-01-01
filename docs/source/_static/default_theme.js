// Dark until the visitor chooses something else, as on the landing page. Runs before Furo
// reads the value.
if (!localStorage.getItem("theme")) localStorage.setItem("theme", "dark");
