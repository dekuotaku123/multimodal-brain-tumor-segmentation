// Assembles screencast frames into an MP4 with real timing; the server wait during inference is compressed.
//   node build_video.mjs <frames_dir> <out.mp4>
import fs from 'node:fs'
import { execFileSync } from 'node:child_process'
const [dir, out] = process.argv.slice(2)
const { frames, marks } = JSON.parse(fs.readFileSync(`${dir}/frames.json`, 'utf8'))
// keep arrival order (it matches what was on screen); tiny timestamp inversions get duration 0 below
const WAIT_TARGET = 2.5
const inWait = (t) => marks.waitStart && t >= marks.waitStart && t < marks.waitEnd
const waitLen = marks.waitEnd - marks.waitStart
const k = waitLen > WAIT_TARGET ? WAIT_TARGET / waitLen : 1
let L = 'ffconcat version 1.0\n'
let total = 0
frames.forEach((f, i) => {
  // last frame: hold until the recorded end (static pages emit no new frames); fallback = last card length
  let d = i < frames.length - 1 ? frames[i + 1].t - f.t : (marks.end ? marks.end - f.t : 11)
  if (inWait(f.t)) d *= k
  d = Math.max(d, 0)
  total += d
  L += `file ${f.file}\nduration ${d.toFixed(4)}\n`
})
L += `file ${frames.at(-1).file}\n`
fs.writeFileSync(`${dir}/list.txt`, L)
console.log('wait compressed', waitLen.toFixed(1), 's ->', (waitLen * k).toFixed(1), 's')
execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', `${dir}/list.txt`,
  '-vf', 'fps=30,scale=1920:1080:flags=lanczos:in_range=pc:out_range=tv,format=yuv420p', '-c:v', 'libx264', '-preset', 'slow', '-crf', '18', '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
  '-profile:v', 'high', '-movflags', '+faststart', '-t', total.toFixed(3), out], { stdio: 'inherit' })
