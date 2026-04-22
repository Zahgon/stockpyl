# ===============================================================================
# stockpyl - gsm_tree Module
# -------------------------------------------------------------------------------
# Author: Larry Snyder
# License: MIT
# ===============================================================================

"""
.. include:: ../../globals.inc

Overview 
--------

The |mod_gsm_tree| module implements Graves and Willems's (2000, 2003) dynamic programming (DP)
algorithm for multi-echelon inventory systems with tree structures. 

.. note:: |node_stage|

The primary data object is the |class_network|, which contains all of the data
for the GSM instance.

.. note:: |fosct_notation|

.. seealso::

	For an overview of multi-echelon inventory optimization in |sp|,
	see the :ref:`tutorial page for multi-echelon inventory optimization<tutorial_meio_page>`.


References
----------
S. C. Graves and S. P. Willems. Optimizing strategic safety stock placement in supply chains. 
*Manufacturing and Service Operations Management*, 2(1):68-83, 2000.

S. C. Graves and S. P. Willems. Erratum: Optimizing strategic safety stock placement in supply chains. 
*Manufacturing and Service Operations Management*, 5(2):176-177, 2003.


API Reference
-------------
"""

import networkx as nx
import copy

from stockpyl.gsm_helpers import *
from stockpyl.helpers import *
from stockpyl.supply_chain_network import SupplyChainNetwork
from stockpyl.supply_chain_node import SupplyChainNode



### OPTIMIZATION ###

def optimize_committed_service_times(tree):
	"""Optimize committed service times using the dynamic programming (DP) algorithm of
	Graves and Willems (2000, 2003).

	``tree`` is the |class_network| containing the instance. The tree need not already have been
	pre-processed using :func:`preprocess_tree` or :func:`relabel_nodes`; this function will do so. 

	Output parameters are expressed using the original labeling of tree, even if the nodes
	are relabeled internally.

	Demands are assumed to be normally distributed. 

	Parameters
	----------
	tree : |class_network|
		The multi-echelon tree network. Current node labels are ignored and may be anything.

	Returns
	-------
	opt_cst : dict
		Dict of optimal CSTs, with node indices as keys and CSTs as values.
	opt_cost : float
		Optimal expected cost of system.
	
	Raises
	------
	ValueError
		If any sink node (node with no successors) has no demand mean or standard devation provided.


	**Example** (Example 6.5):

	.. testsetup:: *

		from stockpyl.gsm_tree import *

	.. doctest::

		>>> from stockpyl.instances import load_instance
		>>> tree = load_instance("example_6_5")
		>>> opt_cst, opt_cost = optimize_committed_service_times(tree)
		>>> opt_cst
		{1: 0, 3: 0, 2: 0, 4: 1}
		>>> opt_cost
		8.277916867529369


	References
	----------
	S. C. Graves and S. P. Willems. Optimizing strategic safety stock placement in supply chains. 
	*Manufacturing and Service Operations Management*, 2(1):68-83, 2000.

	S. C. Graves and S. P. Willems. Erratum: Optimizing strategic safety stock placement in supply chains. 
	*Manufacturing and Service Operations Management*, 5(2):176-177, 2003.
	"""
	pass


def _cst_dp_tree(tree):
	"""Optimize committed service times on pre-processed tree.

	Optimization is performed using the dynamic programming (DP) algorithm of
	Graves and Willems (2000).

	``tree`` is the |class_network| containing the instance. It must be pre-processed
	before calling this function.

	Assumes demand bound over tau periods is of the form
	:math:`z_\\alpha\\sigma\\sqrt{\\tau}`.

	Parameters
	----------
	tree : |class_network|
		The multi-echelon tree network. Current node labels are ignored and may be anything.

	Returns
	-------
	opt_cst : dict
		Dict of optimal CSTs, with node indices as keys and CSTs as values.
	opt_cost : float
		Optimal expected cost of system.

	"""
	pass


def _calculate_theta_out(tree, k_index, S, theta_in_partial, theta_out_partial):
	"""Calculate the function :math:`\\theta^o_k(S)` as described in Section 6.3.6.2 of
	|fosct| [function :math:`f_i(S)` in Section 5 of Graves and Willems
	(2003)].

	Original function is modified in the following ways:
	1. If :math:`S` is greater than the external outbound CST for stage :math:`k`,
	:math:`\\theta^o_k(S)` is calculated as though :math:`S` = external outbound CST. (If :math:`k` is a sink
	stage, :math:`\\theta^o_k(\\cdot)` will never be calculated [:math:`\\theta^i_k(\\cdot)` will be], but
	:math:`k` might have non-zero external outbound CST even if it is not a sink stage.)
	2. The range of values of :math:`SI` for which :math:`c_k(S,SI)` is evaluated begins at
	:math:`\\max\\{\\text{external_inbound_cst}, S - T_k\\}`, not :math:`\\max\\{0, S - T_k\\}`.
	3. The demand bound demand bound over :math:`\\tau` periods is assumed to be of the form
	:math:`z_\\alpha\\sigma\\sqrt{\\tau}`.
	4. When calculating :math:`c_k(S, SI)`, upstream nodes are allowed to use outbound
	CSTs greater than :math:`SI`, and downstream nodes are allowed to use inbound
	CSTs greater than :math:`S`. In effect, this allows multiple inbound/outbound
	CSTs for a single node.

	Parameters
	----------
	tree : |class_network|
		The multi-echelon tree network. Tree must be pre-processed already.
	k_index : int
		Index of node.
	S : int
		Outbound committed service time.
	theta_in_partial : dict
		Dict of values of theta_in function that have been calculated so far
		(i.e., for ``i`` < ``k_index``).
	theta_out_partial : dict
		Dict of values of theta_out function that have been calculated so far
		(i.e., for ``i`` < ``k_index``).

	Returns
	-------
	theta_out_k_S : float
		The value of :math:`\\theta^o_k(S)`.
	best_cst_adjacent : dict
		Dict indicating, for each adjacent stage :math:`i` with :math:`i \\le k`, the CST value
		that minimized :math:`\\theta^o_i(\\cdot)` for the optimal value of :math:`SI`.
		* If :math:`i` serves :math:`k`, then ``best_CST_adjacent[i]`` = the value of :math:`S_i` that
		minimizes :math:`\\theta^o_i(S_i)`.
		* If :math:`i` is served by :math:`k`, then ``best_CST_adjacent[i]`` = the value of :math:`SI_i`
		that minimizes :math:`\\theta^i_i(SI_i)`.
		* If :math:`i = k`, then ``best_CST_adjacent[i]`` = the best value of :math:`SI` chosen in
		minimization of :math:`\\theta^o_k(\\cdot)`.
	"""
	pass


def _calculate_theta_in(tree, k_index, SI, theta_in_partial, theta_out_partial):
	"""Calculate the function :math:`\\theta^i_k(SI)` as described in Section 6.3.6.2 of
	|fosct| [function :math:`g_i(SI)` in Section 5 of Graves and Willems
	(2003)].

	Original function is modified in the following ways:
	1. If :math:`SI` is less than the external inbound CST for stage :math:`k`,
	:math:`\\theta^i_k(SI)` is calculated as though :math:`SI` = external inbound CST. (If :math:`k` is a
	source stage, :math:`\\theta^i_k(\\cdot)` will never be calculated [:math:`\\theta^o_k(\\cdot)` will be], but
	:math:`k` might have non-zero external inbound CST even if it is not a source stage.)
	2. The demand bound demand bound over :math:`\\tau` periods is assumed to be of the form
	:math:`z_\\alpha\\sigma\\sqrt{\\tau}`.
	3. When calculating :math:`c_k(S, SI)`, upstream nodes are allowed to use outbound
	CSTs greater than :math:`SI`, and downstream nodes are allowed to use inbound
	CSTs greater than :math:`S`. In effect, this allows multiple inbound/outbound
	CSTs for a single node.

	Parameters
	----------
	tree : |class_network|
		The multi-echelon tree network. Tree must be pre-processed already.
	k_index : int
		Index of node.
	SI : int
		Inbound committed service time.
	theta_in_partial : dict
		Dict of values of theta_in function that have been calculated so far
		(i.e., for :math:`i < k`).
	theta_out_partial : dict
		Dict of values of theta_out function that have been calculated so far
		(i.e., for :math:`i < k`).

	Returns
	-------
	theta_in_k_SI : float
		The value of :math:`\\theta^i_k(SI)`.
	best_cst_adjacent : dict
		Dict indicating, for each adjacent stage :math:`i` with :math:`i \\le k`, the CST value
		that minimized :math:`\\theta^i_i(\\cdot)` for the optimal value of S.
		* If :math:`i` serves :math:`k`, then ``best_CST_adjacent[i]`` = the value of :math:`S_i` that
		minimizes :math:`\\theta^o_i(S_i)`.
		* If :math:`i` is served by :math:`k`, then ``best_CST_adjacent[i]`` = the value of :math:`SI_i`
		that minimizes :math:`\\theta^i_i(SI_i)`.
		* If :math:`i = k`, then ``best_CST_adjacent[i]`` = the best value of :math:`S` chosen in
		minimization of :math:`theta^i(\\cdot)`.
	"""
	pass


def _calculate_c(tree, k_index, S, SI, theta_in_partial, theta_out_partial):
	"""Calculate :math:`c_k(S,SI)`, the expected holding cost for :math:`N_k` as function of
	inbound and outbound CSTs at node :math:`k`.

	Assumes demand bound over :math:`\\tau` periods is of the form
	:math:`z_\\alpha\\sigma\\sqrt{\\tau}`.

	Upstream nodes are allowed to use outbound CSTs greater than :math:`SI` and
	downstream nodes are allowed to use inbound CSTs greater than :math:`S`.
	In effect, this allows multiple inbound/outbound CSTs for a single :math:`k`.

	Parameters
	----------
	tree : |class_network|
		The multi-echelon tree network. Tree must be pre-processed already.
	k_index : int
		Index of node.
	S : int
		Outbound committed service time.
	SI : int
		Inbound committed service time.
	theta_in_partial : dict
		Dict of values of :math:`\\theta^i` function that have been calculated so far
		(i.e., for :math:`i < k`).
	theta_out_partial : dict
		Dict of values of :math:`\\theta^o` function that have been calculated so far
		(i.e., for :math:`i < k`).

	Returns
	-------
	cost : float
		Value of :math:`c_k(S,SI)`.
	stage_cost : float
		Cost to hold inventory at stage :math:`k` (only) given CSTs of :math:`SI` and :math:`S`.
	best_upstream_S : dict
		Dict indicating, for each :math:`i` that is immediately upstream from :math:`k`,
		the best outbound CST for :math:`i` given :math:`k`'s CSTs of :math:`SI` and :math:`S`.
	best_downstream_SI : dict
		Dict indicating, for each :math:`i` that is immediately downstream from :math:`k`,
		the best inbound CST for :math:`i` given :math:`k`'s CSTs of :math:`SI` and :math:`S`.
	"""
	pass


### GRAPH MANIPULATION ###

def preprocess_tree(tree):
	"""Preprocess the GSM tree. Returns an independent copy.

	If tree is already correctly labeled, does not relabel it.

	Fill node-level attributes: ``net_demand_mean``,
	``net_demand_standard_deviation``, ``larger_adjacent_node``,
	``max_replenishment_time``.

	Fill missing data for ``demand_bound_constant``, ``external_inbound_cst``, and
	``external_outbound_cst attributes``.

	Fill ``max_max_replenishment_time`` network-level attribute.

	Parameters
	----------
	tree : |class_network|
		The multi-echelon tree network. Current node labels are ignored and may be anything.
	start_index : int, optional
		Integer to use as starting (smallest) node label.

	Returns
	-------
	new_tree : |class_network|
		Pre-processed multi-echelon tree network.

	"""
	pass


def relabel_nodes(tree, start_index=0, force_relabel=False):
	"""Perform the node-labeling algorithm described in Section 5 of Graves and
	Willems (2000).

	If tree is already correctly labeled, returns the original tree,
	unless ``force_relabel`` is ``True``, in which case performs the relabeling.

	Does not modify the input tree. Fills ``original_label``,
	``larger_adjacent_node``, and ``larger_adjacent_node_is_downstream`` attributes
	of nodes in new tree, whether or not original tree was already
	correctly labeled.

	Parameters
	----------
	tree : |class_network|
		The multi-echelon tree network.
		Current node labels are ignored (unless the tree is already correctly
		labeled) and may be anything.
	start_index : int, optional
		Integer to use as starting (smallest) node label.
	force_relabel : bool, optional
		If ``True``, function will relabel nodes even if original tree is correctly
		labeled.

	Returns
	-------
	relabeled_tree : |class_network|
		The relabeled tree network.

	"""
	pass


def is_correctly_labeled(tree):
	"""Determine whether tree is already correctly labeled.

	Tree is correctly labeled if all labels are consecutive integers and
	every stage (other than the highest-indexed one) has
	exactly one adjacent stage with a greater index.

	Parameters
	----------
	tree : |class_network|
		The multi-echelon tree network.

	Returns
	-------
	``True`` if tree is already correctly labeled.
	"""
	pass


def _find_larger_adjacent_nodes(tree):
	"""Find larger-indexed adjacent node, for each node in tree.

	After the nodes are relabeled by :func:`relabel_nodes`, each node (except the
	node with the largest index) is adjacent to exactly one node with a
	larger index. Node :math:`k`'s neighbor with larger index is denoted :math:`p(k)` in
	Graves and Willems (2000). This function finds :math:`p(k)` for all :math:`k` and also
	indicates whether :math:`p(k)` is upstream or downstream from :math:`k`.

	Parameters
	----------
	tree : |class_network|
		The multi-echelon tree network.
		Nodes are assumed to have been relabeled using :func:`relabel_nodes`.

	Returns
	-------
	larger_adjacent: dict
		Dict containing index of each node's larger-indexed adjacent node,
		for all nodes except the largest-indexed node. Keys are node indices.
	downstream: dict
		Dict containing, for each node, ``True`` if the larger-indexed adjacent
		node is downstream from the node, ``False`` if it is upstream, for all
		nodes except the largest-indexed node. Keys are node indices.
	"""
	pass


def _longest_paths(tree):
	"""Determine the length of the longest path from any source node to to each
	node :math:`k`.

	Arc lengths are determined by processing times. External inbound CSTs are
	considered source nodes, so having an external inbound CST at node :math:`i` of 5 is
	like having another node that serves node :math:`i` with a processing time of 5.

	Parameters
	----------
	tree : |class_network|
		The multi-echelon tree network.
		Nodes are assumed to have been relabeled using :func:`relabel_nodes`.

	Returns
	-------
	longest_lengths : dict
		Dict of longest paths to each node, with keys equal to node indices. [:math:`M_k`].

	"""
	pass


def _net_demand(tree):
	"""Calculate net demand mean and standard deviation for all nodes in tree.

	Net demand is the demand stream consisting of the external demand for the
	node plus all downstream demand.

	Parameters
	----------
	tree : |class_network|
		The multi-echelon tree network.

	Returns
	-------
	net_means : dict
		Dict of net mean for each node.

	net_standard_deviations : dict
		Dict of net standard deviation for each node.

	"""
	pass


def _connected_subgraph_nodes(tree):
	"""Determine nodes connected to :math:`k` in subgraph on :math:`\\{\\min_k,\\ldots,k\\}`, 
	for each :math:`k`, where :math:`\\min_k` is smallest index in graph. [:math:`N_k`]

	"Connected" does not necessarily mean "adjacent."

	Parameters
	----------
	tree : |class_network|
		The multi-echelon tree network.

	Returns
	-------
	connected_nodes : dict
		Dict of set of connected subgraph nodes for each node.

	"""
	pass


def gsm_to_ssm(tree, p=None):
	"""Convert GSM tree to SSM tree:
	
		- Convert local to echelon holding costs.
		- Convert processing times to lead times.
		- Include stockout cost at demand nodes (if provided).

	Tree must be pre-processed before calling.

	Parameters
	----------
	tree : |class_network|
		The multi-echelon tree network.
	p : float or dict, optional
		Stockout cost to use at demand nodes, or dict indicating stockout cost
		for each demand node. If ``None``, copies ``stockout_cost``
		field from tree for nodes that have it, and does not fill ``stockout_cost``
		for nodes that do not.

	Returns
	-------
	SSM_tree : |class_network|
		SSM representation of tree.
	"""
	pass


