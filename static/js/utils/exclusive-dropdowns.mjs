const bindings = new WeakMap();

export function bindExclusiveDropdowns(root, documentRef, selector = "[data-exclusive-dropdown]") {
  if (!root?.addEventListener || !documentRef?.addEventListener) return () => {};
  if (bindings.has(root)) return bindings.get(root);

  const groups = () => Array.from(root.querySelectorAll(selector));
  const closeAll = () => groups().forEach((group) => { group.open = false; });

  root.addEventListener("click", (event) => {
    const trigger = event.target.closest?.("[data-exclusive-dropdown-trigger]");
    if (!trigger || !root.contains(trigger)) return;
    const group = trigger.closest?.(selector);
    if (!group) return;
    event.preventDefault();
    const opening = !group.open;
    closeAll();
    if (opening) group.open = true;
  });

  documentRef.addEventListener("click", (event) => {
    if (!groups().some((group) => group.open && group.contains(event.target))) closeAll();
  });

  documentRef.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    const openGroup = groups().find((group) => group.open);
    if (!openGroup) return;
    closeAll();
    openGroup.querySelector("[data-exclusive-dropdown-trigger]")?.focus();
    event.preventDefault();
  });

  const dispose = () => {
    closeAll();
    bindings.delete(root);
  };
  bindings.set(root, dispose);
  return dispose;
}
