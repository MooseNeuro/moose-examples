import moose
import pylab
import rdesigneur as rd
rdes = rd.rdesigneur(
    turnOffElec = True,
    diffusionLength = 1e-3, # Default diffusion length is 2 microns
    chemProto = [['makeChemOscillator()', 'osc']],
    # [chemCompt, elecPath, meshType, expr, diffusionLength]
    chemDistrib = [['osc', 'soma', 'dend', '1', 1e-3 ]],
    plotList = [['soma', '1', 'osc/a', 'conc', 'a Conc'],
        ['soma', '1', 'osc/b', 'conc', 'b Conc']]
)

rdes.buildModel()
b = moose.element( '/model/chem/osc/b' )
b.concInit *= 5
moose.reinit()
moose.start( 200 )

rdes.display()
