import type {Point3D} from './types'

export const destinationRadius = .28

export function winningLanding(position: Point3D, target: Point3D): Point3D {
  const dx = position[0] - target[0], dy = position[1] - target[1], dz = position[2] - target[2]
  const distance = Math.hypot(dx, dy, dz)
  // Leave room for the player marker and keep it distinct from the destination core.
  const landingRadius = destinationRadius * .65
  if (distance < 1e-8) return [target[0] - landingRadius, target[1], target[2]]
  const scale = landingRadius / distance
  return [target[0] + dx * scale, target[1] + dy * scale, target[2] + dz * scale]
}
