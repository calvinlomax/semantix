import {describe, expect, it} from 'vitest'
import {destinationRadius, winningLanding} from './destinationSphere'
import type {Point3D} from './types'

describe('winning landing', () => {
  const target: Point3D = [5, 2, -1]

  it('leaves room for the player marker inside the sphere along the approach direction', () => {
    const position = winningLanding([2, 5, 2], target)
    const offset = position.map((value, axis) => value - target[axis])
    expect(Math.hypot(...offset) + .065).toBeLessThan(destinationRadius)
    expect(offset[0]).toBeLessThan(0)
    expect(offset[1]).toBeCloseTo(-offset[0])
    expect(offset[2]).toBeCloseTo(offset[1])
  })

  it('keeps the marker visible when the projected landing coincides with the destination', () => {
    const position = winningLanding(target, target)
    expect(position[0]).toBeLessThan(target[0])
    expect(target[0] - position[0] + .065).toBeLessThan(destinationRadius)
  })
})
