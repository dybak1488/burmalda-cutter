// Minimal DOM double: verifies node identity rather than HTML snapshots.
const assert = require('assert');
const fs = require('fs');
const path = require('path');

class FakeNode {
  constructor(id) { this.dataset = { clipId: id }; this.parent = null; this.video = { paused: false, currentTime: 12 }; }
  remove() { if (this.parent) this.parent.removeChild(this); }
}

class Host {
  constructor() { this.children = []; this._text = ''; }
  insertBefore(node, before) {
    if (node.parent) node.parent.removeChild(node);
    const index = before ? this.children.indexOf(before) : -1;
    if (index < 0) this.children.push(node); else this.children.splice(index, 0, node);
    node.parent = this;
    this.moves = (this.moves || 0) + 1;
  }
  removeChild(node) { this.children = this.children.filter(child => child !== node); node.parent = null; }
  set textContent(value) { this._text = value; for (const child of this.children) child.parent = null; this.children = []; }
  get textContent() { return this._text; }
}

const host = new Host();
const element = { querySelector: selector => selector === '.bc-live-cards' ? host : null };
const props = { value: '' };
let watcher;
const watch = (name, callback) => { assert.strictEqual(name, 'value'); watcher = callback; };
global.document = {
  createElement: () => ({
    set innerHTML(value) { this.ids = [...value.matchAll(/data-clip-id="([^"]+)"/g)].map(match => match[1]); },
    content: { querySelectorAll() { return this.owner.ids.map(id => new FakeNode(id)); } },
    get contentOwner() { return this; },
  }),
};
const createElement = global.document.createElement;
global.document.createElement = () => { const template = createElement(); template.content.owner = template; return template; };

const source = fs.readFileSync(path.join(__dirname, '../../ui/clip_feed.js'), 'utf8');
new Function('element', 'props', 'watch', source)(element, props, watch);
assert.strictEqual(host.textContent, 'Готовые клипы появятся здесь.');

props.value = '<div data-clip-id="a"></div>';
watcher();
const first = host.children[0];
first.video.currentTime = 33;
host.moves = 0;
props.value = '<div data-clip-id="a"></div><div data-clip-id="b"></div>';
watcher();
assert.strictEqual(host.children[0], first, 'existing card/video node is retained');
assert.strictEqual(host.children[0].video.currentTime, 33, 'playback state is untouched');
assert.deepStrictEqual(host.children.map(node => node.dataset.clipId), ['a', 'b']);
assert.strictEqual(host.moves, 1, 'only the new card is inserted');
props.value = '<div data-clip-id="b"></div>';
watcher();
assert.deepStrictEqual(host.children.map(node => node.dataset.clipId), ['b']);
console.log('clip feed DOM reconciler: ok');
