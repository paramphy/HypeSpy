import hyperspectralspy as hs

def test_cube_shape():

    cube = hs.load(r"tests\cube1.bil")

    assert cube.shape == (800,900,300)