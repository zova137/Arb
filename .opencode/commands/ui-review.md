# Manual UI Review Checklist

Perform this checklist before completing any UI task. Check each item and document any failures.

## Page structure

- [ ] Page has a clear title or section header
- [ ] Navigation correctly identifies current page
- [ ] Back/forward navigation preserves all state
- [ ] No orphaned widgets or empty groups remain
- [ ] All tab labels are concise and readable

## Layout & sizing

- [ ] Content fits without clipping at 1280×720
- [ ] Content fits without clipping at 1920×1080
- [ ] Horizontal scrollbar does not appear unnecessarily
- [ ] Long parameter panels are vertically scrollable
- [ ] Image viewers are as large as practical
- [ ] Splitters are used where user resizing is beneficial
- [ ] Fixed footer keeps primary actions visible
- [ ] Compact layout (QFormLayout or QGridLayout) used for parameters

## Control visibility

- [ ] Irrelevant controls are hidden (not just disabled) when method changes
- [ ] Hybrid/puncta controls only visible for hybrid method
- [ ] Cleanup controls are in a collapsible section
- [ ] Threshold low/high only visible for hysteresis/bg-mult methods
- [ ] Gaussian sigma only visible for Gaussian method
- [ ] Morph radius only visible for morphological method
- [ ] Percentile only visible for percentile method
- [ ] Z-score controls only visible for Z-score method
- [ ] Reference image selector only visible for reference-based methods

## Buttons & actions

- [ ] Primary action button is visually distinct
- [ ] Destructive actions (Clear, Reset) have clear labels
- [ ] All buttons have tooltips
- [ ] Disabled buttons have a visible disabled state
- [ ] Progress bar shown during long operations
- [ ] Batch operations show progress and support cancellation

## Image viewers

- [ ] Zoom In / Zoom Out buttons present
- [ ] Zoom slider present
- [ ] Fit to Window button present
- [ ] 100% (actual size) button present
- [ ] Zoom percentage displayed
- [ ] Mouse wheel zoom works
- [ ] Pan (click-and-drag) works
- [ ] Zoom/pan does not alter scientific data

## Visual consistency

- [ ] Preview labels use consistent dark border style (`background: #111; border: 1px solid #ccc`)
- [ ] Help buttons use consistent round style
- [ ] Text is readable on all backgrounds
- [ ] Section headings are visually distinct
- [ ] Alternating row colors in tables
- [ ] Invalid records clearly marked (red highlighting)

## Accessibility

- [ ] Tab order follows logical reading order
- [ ] All interactive elements reachable by keyboard
- [ ] Focus rectangles visible
- [ ] Color is not the only status indicator
- [ ] Tooltips describe each control's purpose

## Labels & units

- [ ] All spinboxes have clear labels
- [ ] Units (px, µm, %, mm, deg) shown where applicable
- [ ] Labels do not overflow or clip

## Scientific data integrity

- [ ] Preview images are clearly not scientific output
- [ ] Source data is never modified by display operations
- [ ] Original dtype preserved; normalization is display-only
- [ ] Cached results not overwritten by stale previews

## Test verification

- [ ] Panel tests pass
- [ ] Page tests pass
- [ ] No regressions in related tests
