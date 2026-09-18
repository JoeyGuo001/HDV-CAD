sk0 = Sketch(plane={"normal": [0, 0, 1], "origin": [0, 0, 0], "x": [1, 0, 0]})
p0_0 = Profile()
p0_0.addLoop(Loop().moveTo(0, 0).circle(5))
sk0.addProfile(p0_0)
shape0 = Extrude(sk0, distance=10)
# End of code
