# Agent Guidelines for fsdatalab.github.io

This repository is the Jekyll website and blog for the Full Stack Data Lab (`https://fsdatalab.github.io`), built with the `github-pages` gem (`Gemfile`).

- Layouts live in `_layouts/`, shared partials in `_includes/`, site styles in `assets/css/lab.css`, and interactive scripts in `assets/js/`.
- Blog posts live in `_posts/` and Q&A pages in `_questions/`.
- Build locally with `bundle exec jekyll build` (or serve `_site/` over HTTP) and verify rendered pages in a real browser on both desktop and mobile viewports.

## Interactive and Visual Blog Posts & Site UI

When creating or editing interactive visuals, charts, playgrounds, animations, or site UI, follow these guidelines (adapted from Sam Rose's [@samwho thread](https://x.com/samwho/status/2138314134546440269)):

1. **Prefer CSS transitions and the Web Animations API over `requestAnimationFrame` loops.**
   - Avoid `requestAnimationFrame` for DOM or UI animations; it runs on the main JS thread, prevents GPU offloading, and can be capped at 60fps in Safari. Use CSS transitions (animating GPU-composited properties like `transform` and `opacity`, not layout properties like `width`/`height`/`top`) or `element.animate()`.
   - Avoid `<canvas>` unless pixel-level rendering or very high element counts genuinely require it; prefer HTML/CSS and inline SVG.

2. **Handle `<canvas>` DPI, zoom, and resize correctly (when canvas is necessary).**
   - Scale the canvas backing store (`canvas.width`, `canvas.height`) by `window.devicePixelRatio` while sizing its CSS dimensions independently so it stays sharp on high-DPI displays.
   - Listen for `window.devicePixelRatio` changes (page zoom or moving between monitors) using `window.matchMedia(\`(resolution: \${window.devicePixelRatio}dppx)\`)` and re-registering the listener on change.
   - Redraw immediately after resizing the canvas (setting `.width` or `.height` clears the canvas, which causes flashing if redrawing waits for the next animation frame).

3. **Pause animations when offscreen.**
   - Use `IntersectionObserver` to pause any continuous or repeating animation whenever its element leaves the viewport, and honor `prefers-reduced-motion: reduce`.

4. **Prevent layout shift.**
   - Nothing should move on initial load or user interaction except what was intentionally animated.
   - Reserve space using fixed `aspect-ratio` (or explicit `width`/`height` attributes on images/SVGs) and `min-height` on dynamic status lines or chip rows whose wrapping can change during interaction. Keep variable-height sections (such as expandable `<details>` tables) below interactive controls.

5. **Let the user control when things happen.**
   - Avoid "on rails" auto-playing animations or timer-driven state changes. Advance state or update visuals in response to explicit user controls (buttons, sliders, steppers) so readers control the pace and see clear cause and effect.

6. **Put controls below visuals.**
   - Place sliders, buttons, steppers, and inputs below the chart or visual they control so mobile users do not have to reach over or obscure the visual while interacting with it.

7. **Handle touch, scroll, and dragging cleanly.**
   - Apply `touch-action: manipulation` on buttons and interactive triggers to prevent double-tap-to-zoom delay on mobile.
   - Never trap vertical page scroll inside a widget; restrict `touch-action: none` to narrow drag handles rather than full-width rows or containers.
   - For drag interactions, capture the pointer on `pointerdown` (`element.setPointerCapture(event.pointerId)`) so the drag is not lost if the pointer moves off the element.

8. **Offload heavy work to Web Workers.**
   - Move expensive computation off the main thread into Web Workers (and use `OffscreenCanvas` if heavy canvas rendering would otherwise drop frames).

9. **Verify accessibility across vision and assistive-tech modes.**
   - Check visuals in Chrome DevTools with vision-deficiency emulation (color-blindness such as protanopia/"no red", deuteranopia, achromatopsia; low contrast; blurred vision). Never rely on color alone — pair series with dash patterns, distinct marker shapes, or text labels, and meet WCAG contrast ratios.
   - Inspect the accessibility tree and screen-reader output: provide clear `:focus-visible` states, `aria-pressed` on toggle buttons, `aria-valuetext` on non-linear sliders, `role="group"` (not `role="img"`) on interactive SVGs with named child buttons, and scoped `aria-live="polite"` regions (never wrap large tables or full widget DOM trees in `aria-live`).

10. **Profile rendering and frame budget.**
    - Use Chrome DevTools Rendering tools (such as Paint flashing) to catch unintended repaints.
    - Profile interactive flows targeting 60fps (`<= 16.6ms`/frame) under 4x CPU throttling. Do not rely on the DevTools FPS meter overlay while DevTools is open and mutating the DOM.

11. **Prefer plain web platform code over heavy libraries.**
    - Build charts, steppers, drag-and-drop, and interactive widgets with standard HTML, CSS, SVG, and vanilla JavaScript instead of pulling in third-party UI or charting libraries whenever practical.
