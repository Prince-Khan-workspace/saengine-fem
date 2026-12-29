/*---------------------------------------------------------------------------------------------
 *  Copyright (c) SAEngine contributors. All rights reserved.
 *  Licensed under the AGPL-3.0-only license. See LICENSE in the repository root for license information.
 *--------------------------------------------------------------------------------------------*/

import { localize } from '../../../../nls.js';
import { registerU6ePanels } from '../../saengineRibbon/browser/u6ePanels.js';

registerU6ePanels([
	{ id: 'fem.notionalLoads', method: 'fem/notionalLoads', part: 'fem', title: localize('u6e.fem.notionalLoads', "Notional Loads") },
	{ id: 'fem.patternLive', method: 'fem/patternLive', part: 'fem', title: localize('u6e.fem.patternLive', "Pattern Live Loads") },
	{ id: 'fem.snowRainLoads', method: 'fem/snowRainLoads', part: 'fem', title: localize('u6e.fem.snowRainLoads', "Snow & Rain Loads") },
	{ id: 'fem.thermalLoads', method: 'fem/thermalLoads', part: 'fem', title: localize('u6e.fem.thermalLoads', "Thermal Loads") },
	{ id: 'fem.floodLoads', method: 'fem/floodLoads', part: 'fem', title: localize('u6e.fem.floodLoads', "Flood Loads") },
	{ id: 'fem.stairCraneLoads', method: 'fem/stairCraneLoads', part: 'fem', title: localize('u6e.fem.stairCraneLoads', "Stair & Crane Loads") },
	{ id: 'fem.loadCombinations', method: 'fem/loadCombinations', part: 'fem', title: localize('u6e.fem.loadCombinations', "Load Combinations Audit") },
	{ id: 'fem.spectralHazard', method: 'fem/spectralHazard', part: 'fem', title: localize('u6e.fem.spectralHazard', "Spectral Hazard") },
	{ id: 'fem.seismicSummary', method: 'fem/seismicSummary', part: 'fem', title: localize('u6e.fem.seismicSummary', "Seismic Summary") },
	{ id: 'fem.groundMotions', method: 'fem/groundMotions', part: 'fem', title: localize('u6e.fem.groundMotions', "Ground Motions") },
	{ id: 'fem.linearTimeHistory', method: 'fem/linearTimeHistory', part: 'fem', title: localize('u6e.fem.linearTimeHistory', "Linear Time History") },
	{ id: 'fem.irregularities', method: 'fem/irregularities', part: 'fem', title: localize('u6e.fem.irregularities', "Seismic Irregularities") },
	{ id: 'fem.torsionalEffects', method: 'fem/torsionalEffects', part: 'fem', title: localize('u6e.fem.torsionalEffects', "Torsional Effects") },
	{ id: 'fem.twoLevelSeismic', method: 'fem/twoLevelSeismic', part: 'fem', title: localize('u6e.fem.twoLevelSeismic', "Two-Level Seismic") },
	{ id: 'fem.floorSpectra', method: 'fem/floorSpectra', part: 'fem', title: localize('u6e.fem.floorSpectra', "Floor Spectra") },
	{ id: 'fem.isolationDampers', method: 'fem/isolationDampers', part: 'fem', title: localize('u6e.fem.isolationDampers', "Isolation & Dampers") },
	{ id: 'fem.windSpeedFactors', method: 'fem/windSpeedFactors', part: 'fem', title: localize('u6e.fem.windSpeedFactors', "Wind Speed Factors") },
	{ id: 'fem.gustResponse', method: 'fem/gustResponse', part: 'fem', title: localize('u6e.fem.gustResponse', "Gust Response") },
	{ id: 'fem.peakVelocityPressure', method: 'fem/peakVelocityPressure', part: 'fem', title: localize('u6e.fem.peakVelocityPressure', "Peak Velocity Pressure") },
	{ id: 'fem.localPressures', method: 'fem/localPressures', part: 'fem', title: localize('u6e.fem.localPressures', "Local Pressures") },
	{ id: 'fem.windComfort', method: 'fem/windComfort', part: 'fem', title: localize('u6e.fem.windComfort', "Wind Comfort") },
	{ id: 'fem.openStructures', method: 'fem/openStructures', part: 'fem', title: localize('u6e.fem.openStructures', "Open Structures") },
	{ id: 'fem.pushoverAnalysis', method: 'fem/pushoverAnalysis', part: 'fem', title: localize('u6e.fem.pushoverAnalysis', "Pushover Analysis") },
	{ id: 'fem.nonlinearHistory', method: 'fem/nonlinearHistory', part: 'fem', title: localize('u6e.fem.nonlinearHistory', "Nonlinear History") },
	{ id: 'fem.pDeltaBuckling', method: 'fem/pDeltaBuckling', part: 'fem', title: localize('u6e.fem.pDeltaBuckling', "P-Delta & Buckling") },
	{ id: 'fem.stagedConstruction', method: 'fem/stagedConstruction', part: 'fem', title: localize('u6e.fem.stagedConstruction', "Staged Construction") },
	{ id: 'fem.creepShrinkage', method: 'fem/creepShrinkage', part: 'fem', title: localize('u6e.fem.creepShrinkage', "Creep & Shrinkage") },
	{ id: 'fem.ssiSprings', method: 'fem/ssiSprings', part: 'fem', title: localize('u6e.fem.ssiSprings', "Soil-Structure Interaction") },
	{ id: 'fem.swayDrift', method: 'fem/swayDrift', part: 'fem', title: localize('u6e.fem.swayDrift', "Sway & Drift") },
	{ id: 'fem.floorVibration', method: 'fem/floorVibration', part: 'fem', title: localize('u6e.fem.floorVibration', "Floor Vibration") },
	{ id: 'fem.differentialSettlement', method: 'fem/differentialSettlement', part: 'fem', title: localize('u6e.fem.differentialSettlement', "Differential Settlement") },
	{ id: 'fem.punchingShear', method: 'fem/punchingShear', part: 'fem', title: localize('u6e.fem.punchingShear', "Punching Shear") },
	{ id: 'fem.deflectionCheck', method: 'fem/deflectionCheck', part: 'fem', title: localize('u6e.fem.deflectionCheck', "Deflection Check") },
	{ id: 'fem.crackControl', method: 'fem/crackControl', part: 'fem', title: localize('u6e.fem.crackControl', "Crack Control") },
	{ id: 'fem.torsionDesign', method: 'fem/torsionDesign', part: 'fem', title: localize('u6e.fem.torsionDesign', "Torsion Design") },
	{ id: 'fem.capacitySeismicDetailing', method: 'fem/capacitySeismicDetailing', part: 'fem', title: localize('u6e.fem.capacitySeismicDetailing', "Capacity & Seismic Detailing") },
	{ id: 'fem.fireSteelConnections', method: 'fem/fireSteelConnections', part: 'fem', title: localize('u6e.fem.fireSteelConnections', "Fire, Steel & Connections") },
	{ id: 'studies.specialStructures', method: 'studies/specialStructures', part: 'studies', title: localize('u6e.studies.specialStructures', "Special Structures") },
]);
