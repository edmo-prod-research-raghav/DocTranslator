---
name: Lexicon Enterprise Evolution
colors:
  surface: '#f7f9fb'
  surface-dim: '#d8dadc'
  surface-bright: '#f7f9fb'
  surface-container-lowest: '#ffffff'
  surface-container-low: '#f2f4f6'
  surface-container: '#eceef0'
  surface-container-high: '#e6e8ea'
  surface-container-highest: '#e0e3e5'
  on-surface: '#191c1e'
  on-surface-variant: '#45474c'
  inverse-surface: '#2d3133'
  inverse-on-surface: '#eff1f3'
  outline: '#75777d'
  outline-variant: '#c5c6cd'
  surface-tint: '#545f73'
  primary: '#091426'
  on-primary: '#ffffff'
  primary-container: '#1e293b'
  on-primary-container: '#8590a6'
  inverse-primary: '#bcc7de'
  secondary: '#565e74'
  on-secondary: '#ffffff'
  secondary-container: '#dae2fd'
  on-secondary-container: '#5c647a'
  tertiary: '#051426'
  on-tertiary: '#ffffff'
  tertiary-container: '#1b293c'
  on-tertiary-container: '#8290a7'
  error: '#ba1a1a'
  on-error: '#ffffff'
  error-container: '#ffdad6'
  on-error-container: '#93000a'
  primary-fixed: '#d8e3fb'
  primary-fixed-dim: '#bcc7de'
  on-primary-fixed: '#111c2d'
  on-primary-fixed-variant: '#3c475a'
  secondary-fixed: '#dae2fd'
  secondary-fixed-dim: '#bec6e0'
  on-secondary-fixed: '#131b2e'
  on-secondary-fixed-variant: '#3f465c'
  tertiary-fixed: '#d5e3fd'
  tertiary-fixed-dim: '#b9c7e0'
  on-tertiary-fixed: '#0d1c2f'
  on-tertiary-fixed-variant: '#3a485c'
  background: '#f7f9fb'
  on-background: '#191c1e'
  surface-variant: '#e0e3e5'
typography:
  display-lg:
    fontFamily: Hanken Grotesk
    fontSize: 48px
    fontWeight: '700'
    lineHeight: 56px
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Hanken Grotesk
    fontSize: 32px
    fontWeight: '600'
    lineHeight: 40px
    letterSpacing: -0.01em
  headline-lg-mobile:
    fontFamily: Hanken Grotesk
    fontSize: 28px
    fontWeight: '600'
    lineHeight: 36px
  headline-md:
    fontFamily: Hanken Grotesk
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
  body-lg:
    fontFamily: Inter
    fontSize: 18px
    fontWeight: '400'
    lineHeight: 28px
  body-md:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 24px
  body-sm:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '400'
    lineHeight: 20px
  label-md:
    fontFamily: JetBrains Mono
    fontSize: 13px
    fontWeight: '500'
    lineHeight: 16px
    letterSpacing: 0.02em
  label-sm:
    fontFamily: JetBrains Mono
    fontSize: 11px
    fontWeight: '500'
    lineHeight: 14px
    letterSpacing: 0.04em
rounded:
  sm: 0.125rem
  DEFAULT: 0.25rem
  md: 0.375rem
  lg: 0.5rem
  xl: 0.75rem
  full: 9999px
spacing:
  base: 4px
  xs: 4px
  sm: 8px
  md: 16px
  lg: 24px
  xl: 40px
  container-max: 1280px
  gutter: 24px
---

## Brand & Style

This design system is built for high-stakes enterprise environments where clarity, speed of cognition, and professional authority are paramount. The brand personality is disciplined, intellectual, and precise. It avoids the "playful" trends of consumer tech in favor of a sophisticated, editorial aesthetic that feels more like a premium financial journal than a social app.

The style is a refined **Modern Minimalism** with a focus on **Bold Borders** and high-quality typography. We lean into structural rigidity to convey stability. There are no shadows, no gradients, and no blurs. Depth is achieved solely through tonal layering and hair-line strokes, ensuring the UI remains crisp on all displays and accessible in high-density data scenarios.

## Colors

The palette is anchored in a sequence of deep slates and indigos to establish a "Deep UI" foundation. 

- **Primary & Secondary:** We use a hierarchy of Slates (`#1E293B` and `#0F172A`) for text and core structural elements. This provides a softer, more sophisticated alternative to pure black.
- **Accent:** A single, vibrant Blue (`#2563EB`) is reserved strictly for primary actions and critical indicators. This creates a high-contrast focal point against the otherwise monochromatic backdrop.
- **Backgrounds:** The interface utilizes a "Paper" strategy. Surfaces use `#FFFFFF`, while the base application background uses a subtle off-white Slate (`#F8FAFC`) to differentiate the container from the content.
- **Borders:** All borders use a consistent `#E2E8F0`. They are the primary tool for definition in the absence of shadows.

## Typography

The typography system uses a tri-font approach to maximize legibility and information hierarchy:

1.  **Hanken Grotesk (Headlines):** A modern, sharp sans-serif that provides a "designed" feel for large titles. Its geometry is precise, echoing the engineering-led nature of the product.
2.  **Inter (Body):** The workhorse for all prose and UI labels. It is highly legible at small sizes and provides a neutral, professional tone.
3.  **JetBrains Mono (Technical Labels):** Used for metadata, status tags, and data values. This introduces a subtle "utility" feel that reminds the user they are interacting with a precise tool.

Maintain tight line-heights for headlines to keep them impactful, but allow generous leading (1.5x) for body copy to ensure long-form readability.

## Layout & Spacing

This design system employs a **Fixed Grid** philosophy for desktop layouts and a **Fluid Fluid** approach for mobile. 

- **The 4px Scale:** All spacing must be a multiple of 4px. Use `16px` (md) as the default padding for components like cards and input fields.
- **Grid Model:** A standard 12-column grid with 24px gutters. In enterprise dashboards, allow for a 280px fixed-width sidebar, with the remaining content area following the 12-column grid.
- **Density:** Provide two density modes. "Standard" uses 16px internal padding, while "Compact" (for data-heavy tables) reduces this to 8px.
- **Alignment:** Content should always be left-aligned to establish a strong vertical "axis of interaction," improving scanability.

## Elevation & Depth

In this design system, depth is **binary**. We do not use Z-axis shadows to indicate height. Instead, we use:

1.  **Tonal Stacking:** Use the base background (`#F8FAFC`) as level 0. Level 1 surfaces (Cards, Modals) are pure White (`#FFFFFF`) with a 1px Slate border.
2.  **Contrast Borders:** To indicate an element is "raised" or active (like a dropdown menu or an open popover), increase the border weight to 2px or darken the border color to Primary Slate (`#1E293B`).
3.  **Inclusion:** Elements that are "sunken" (like search bars or empty states) use a subtle grey background (`#F1F5F9`) with an inset 1px border.

## Shapes

The shape language is "Soft-Technical." We avoid the aggressive circularity of consumer apps in favor of structural corners.

- **Global Radius:** A standard radius of `4px` (`0.25rem`) is applied to all components (buttons, inputs, cards). This is just enough to take the "edge" off the UI without losing the professional, rigid feel.
- **Internal Components:** Small UI elements like Checkboxes and Chips should maintain the `4px` radius.
- **Exceptions:** Never use pill-shaped buttons. All buttons must be rectangular with the standard 4px corner.

## Components

- **Buttons:** Primary buttons are Solid Primary Slate (`#1E293B`) with White text. Secondary buttons are White with a 1px border and Primary Slate text. Accent actions use the Blue (`#2563EB`). No hover shadows; use a 10% opacity overlay on hover.
- **Input Fields:** Use 1px borders. The label should be in `label-md` (JetBrains Mono) sitting above the field. Active states use a 2px Primary Slate border—no "glow" effects.
- **Cards:** Cards are pure White with a 1px border (`#E2E8F0`). Header sections within cards should be separated by a horizontal 1px rule.
- **Chips/Tags:** Use a "Utility" style—rectangles with 4px corners, using `label-sm` (JetBrains Mono). Backgrounds should be very pale tints of the status color (e.g., pale green for "Success") with high-contrast text.
- **Data Tables:** These are the heart of the system. Use 0px borders between rows, only horizontal separators. Headers should be in `label-sm` with a subtle grey background.
- **Navigation:** Sidebar navigation uses a "Highlight" state consisting of a 4px vertical bar of the Accent Blue on the left edge of the active item.