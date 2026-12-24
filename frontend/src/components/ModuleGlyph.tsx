import { ArrowRightToLine, ArrowRightFromLine, Brackets, Waypoints, Combine, ScanLine, Grid3X3, ChartSpline, Sigma, Layers3, SlidersHorizontal, UnfoldVertical, BrainCircuit } from 'lucide-react'
import { MODULE_BY_TYPE } from '../lib/modules'
import type { ModuleType } from '../types'

const glyphs = {
  input: ArrowRightToLine, output: ArrowRightFromLine, linear: Waypoints,
  flatten: UnfoldVertical, conv2d: Grid3X3, add: Combine, loss: Sigma,
  optimizer: SlidersHorizontal, layer_norm: ScanLine, attention: BrainCircuit,
  positional_encoding: Brackets, encoder: Layers3, decoder: Layers3,
}

export function ModuleGlyph({ type }: { type: ModuleType }) {
  const Glyph = glyphs[type as keyof typeof glyphs] ?? ChartSpline
  return <Glyph className="module-glyph" color={MODULE_BY_TYPE[type].color} aria-hidden />
}
