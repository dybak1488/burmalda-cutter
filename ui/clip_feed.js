// Keep existing video elements when a new immutable clip is appended.
const cards = new Map();
function syncClipFeed() {
    const host = element.querySelector('.bc-live-cards');
    if (!host) return;
    const template = document.createElement('template');
    template.innerHTML = props.value || '';
    const incoming = Array.from(template.content.querySelectorAll('[data-clip-id]'));
    const wanted = new Set(incoming.map(node => node.dataset.clipId));
    for (const [id, node] of cards) {
        if (!wanted.has(id)) {
            node.remove();
            cards.delete(id);
        }
    }
    for (const child of Array.from(host.children)) {
        if (!child.dataset.clipId || !wanted.has(child.dataset.clipId)) child.remove();
    }
    incoming.forEach((fresh, index) => {
        const id = fresh.dataset.clipId;
        const node = cards.get(id) || fresh;
        cards.set(id, node);
        // Do not reinsert unchanged nodes: DOM moves can interrupt native playback.
        if (host.children[index] !== node) host.insertBefore(node, host.children[index] || null);
    });
    if (!incoming.length) host.textContent = 'Готовые клипы появятся здесь.';
}
syncClipFeed();
watch('value', syncClipFeed);
