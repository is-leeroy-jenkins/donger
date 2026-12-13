'''
  ******************************************************************************************
      Assembly:                dongr
      Filename:                grok.py
      Author:                  Terry D. Eppler
      Created:                 05-31-2022

      Last Modified By:        Terry D. Eppler
      Last Modified On:        12-27-2025
  ******************************************************************************************
  <copyright file="grok.py" company="Terry D. Eppler">

	     grok.py
	     Copyright ©  2024  Terry Eppler

     Permission is hereby granted, free of charge, to any person obtaining a copy
     of this software and associated documentation files (the “Software”),
     to deal in the Software without restriction,
     including without limitation the rights to use,
     copy, modify, merge, publish, distribute, sublicense,
     and/or sell copies of the Software,
     and to permit persons to whom the Software is furnished to do so,
     subject to the following conditions:

     The above copyright notice and this permission notice shall be included in all
     copies or substantial portions of the Software.

     THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
     INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
     FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT.
     IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
     DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
     ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
     DEALINGS IN THE SOFTWARE.

     You can contact me at:  terryeppler@gmail.com or eppler.terry@epa.gov

  </copyright>
  <summary>
    Grok xAI API  for dongr.
  </summary>
  ******************************************************************************************
'''
import base64
import json
import io
import zipfile
import xml.etree.ElementTree as ET
import pymupdf
import requests
from datetime import datetime
from pydantic import BaseModel
from urllib.parse import urlsplit
from pathlib import Path
from typing import Any, List, Optional, Dict, Union
import config as cfg
from boogr import Error, Logger
from xai_sdk.proto import chat_pb2
from xai_sdk import Client
from xai_sdk.tools import web_search, x_search, collections_search, code_execution
from xai_sdk.chat import user, system, image, file, assistant
from xai_sdk.types import IncludeOptionMap

def encode_image( image_path: str ) -> str:
	"""Encode image.
	
	Purpose:
	    Reads a local image file and returns its base64-encoded text.
	
	Args:
	    image_path (str): Required local image file path.
	
	Returns:
	    str: Base64-encoded image content.
	
	Raises:
	    Error: Logged file-access or argument error.
	"""
	try:
		throw_if( 'image_path', image_path )
		if not isinstance( image_path, str ):
			raise TypeError( 'image_path must be a string.' )
		with open( image_path, 'rb' ) as image_file:
			return base64.b64encode( image_file.read( ) ).decode( 'utf-8' )
	except Exception as e:
		exception = Error( e )
		exception.module = 'grok'
		exception.cause = 'encode_image'
		exception.method = 'encode_image( image_path: str ) -> str:'
		Logger( ).write( exception )
		raise exception

def throw_if( name: str, value: object ) -> None:
	"""Throw if.
	
	Purpose:
	    Validates that a required argument contains a usable value before the surrounding workflow
	    continues. This guard centralizes early validation so provider wrappers and UI routines
	    fail
	    with consistent, readable error messages.
	
	Args:
	    name (str): Name value used by the operation.
	    value (object): Value used by the operation.
	
	Returns:
	    None: This function performs its work through side effects and does not return a value."""
	if value is None:
		raise ValueError( f'Argument "{name}" cannot be None.' )
	
	if isinstance( value, str ) and not value.strip( ):
		raise ValueError( f'Argument "{name}" cannot be empty.' )

	if isinstance( value, ( list, tuple, dict, set, bytes, bytearray ) ) and not value:
		raise ValueError( f'Argument "{name}" cannot be empty.' )

class Grok( ):
	"""Shared xAI client configuration and provider state.

	Purpose:
		Initialize the environment-backed API settings and the conversation fields used by
		Donger's specialized providers without opening a connection.

	Attributes:
		api_key (Optional[str]): Credential loaded from config.XAI_API_KEY.
		timeout (Optional[float]): Request deadline in seconds.
		base_url (Optional[str]): Root URL for xAI inference requests.
		model (Optional[str]): Active provider model identifier.
		store_messages (Optional[bool]): Whether to persist the conversation on the server.
		response_format (Any): Output selection or structured schema.
		temperature (Optional[float]): Sampling temperature.
		top_percent (Optional[float]): Nucleus probability mass.
		frequency_penalty (Optional[float]): Penalty for repeated tokens.
		presence_penalty (Optional[float]): Penalty for previously used tokens.
		max_output_tokens (Optional[int]): Response token budget.
		tool_choice (Optional[str]): Tool selection policy.
		tools (Optional[List[Any]]): Selected server tools.
		stops (Optional[List[str]]): Sequences that terminate generation.
		instructions (Optional[str]): System-level instructions.
		content (Optional[str]): Current message text.
		messages (Optional[List[Dict[str, Any]]]): Conversation history.
		collections (Optional[Dict[str, str]]): Collection labels mapped to provider identifiers.
		stores (Optional[Dict[str, str]]): Configured vector store identifiers.
		files (Optional[Dict[str, str]]): Document names mapped to file identifiers.
	"""
	api_key: Optional[ str ]
	timeout: Optional[ float ]
	base_url: Optional[ str ]
	model: Optional[ str ]
	store_messages: Optional[ bool ]
	response_format: Any
	temperature: Optional[ float ]
	top_percent: Optional[ float ]
	frequency_penalty: Optional[ float ]
	presence_penalty: Optional[ float ]
	max_output_tokens: Optional[ int ]
	tool_choice: Optional[ str ]
	tools: Optional[ List[ Any ] ]
	stops: Optional[ List[ str ] ]
	instructions: Optional[ str ]
	content: Optional[ str ]
	messages: Optional[ List[ Dict[ str, Any ] ] ]
	collections: Optional[ Dict[ str, str ] ]
	stores: Optional[ Dict[ str, str ] ]
	files: Optional[ Dict[ str, str ] ]
	
	def __init__( self ) -> None:
		"""Initialize shared provider state.

		Purpose:
			Read the configured inference endpoint and credential and initialize empty request state.

		Returns:
			None: The provider is ready for subclass configuration.
		"""
		self.api_key = cfg.XAI_API_KEY
		self.base_url = cfg.XAI_BASE_URL
		self.timeout = None
		self.instructions = None
		self.store_messages = None
		self.model = None
		self.max_output_tokens = None
		self.temperature = None
		self.top_percent = None
		self.tool_choice = None
		self.tools = [ ]
		self.frequency_penalty = None
		self.presence_penalty = None
		self.response_format = None
		self.content = None
		self.messages = [ ]
		self.stops = [ ]
		self.stores = None
		self.collections = None
		self.files = None

class Chat( Grok ):
	"""Provide xAI Grok text-generation workflow support.
	
	Purpose:
		Provides synchronous and streaming text generation through the xAI Python SDK. The
		class builds provider-native chat, tool, conversation-history, structured-output, and
		reasoning configuration from arguments assigned to object members before executing an
		xAI request.
	
	Attributes:
		client (Optional[Client]): xAI SDK client.
		chat (Any): Provider chat object used by the current request.
		model (str): Grok model used by the current request.
		prompt (str): User prompt used by the current request.
		temperature (Optional[float]): Sampling temperature from 0 to 2, or None for the model default.
		top_percent (Optional[float]): Nucleus sampling probability in (0, 1]. Zero or None omits top_p.
		frequency_penalty (float): Compatibility parameter. Only zero is supported.
		presence_penalty (float): Compatibility parameter. Only zero is supported.
		max_output_tokens (Optional[int]): Nonnegative token limit. Zero or None uses the provider default.
		stops (List[str]): Stop sequences.
		store_messages (bool): Indicates whether xAI stores request messages.
		stream (bool): Indicates whether streaming is enabled.
		response_format (Any): Provider structured-output configuration.
		context (List[Dict[str, Any]]): Prior conversation messages.
		instructions (str): Optional system instruction.
		include (List[str]): Response options supported by the installed SDK.
		tool_choice (str): Provider tool-selection mode.
		previous_id (str): Previous stored response identifier.
		previous_response_id (str): Previous stored response identifier.
		parallel_tools (bool): Indicates whether parallel tool calls are enabled.
		max_tools (int): Maximum agentic turns. A turn may contain multiple tool calls. Zero omits the limit.
		tools (List[Any]): Application-selected tool names or tool definitions.
		tool_objects (List[Any]): Provider-ready tool objects.
		tool_settings (Dict[str, Any]): Current tool factory arguments.
		reasoning (str): Requested reasoning-effort level.
		allowed_domains (List[str]): Up to five allowed Web Search domains, exclusive of exclusions.
		vector_store_ids (List[str]): Collection identifiers used by Collections Search.
		output_text (str): Text extracted from the latest response.
		response (Any): Latest xAI response.
		usage (Any): Usage metadata from the latest response.
		background (bool): Compatibility flag for foreground execution.
		chat_values (Dict[str, Any]): Keyword arguments for native chat creation.
		chunk_content (str): Latest incremental text from a streaming response.
		collections (Dict[str, str]): Collection labels mapped to provider IDs.
		files (Dict[str, str]): Document names mapped to provider file IDs.
		message_content (str): Current history message text.
		parts (List[str]): Streamed text fragments in arrival order.
		response_content (str): Text received from the native chat response.
		response_schema (Any): Structured output schema or Pydantic model class.
		role (str): Conversation role of the current message.
		stream_handler (Any): Optional callback receiving each text delta.
		timeout (float): Request deadline in seconds.
		tool_name (str): Selected server tool identifier.
	"""
	background: Optional[ bool ]
	chat_values: Optional[ Dict[ str, Any ] ]
	chunk_content: Optional[ str ]
	collections: Optional[ Dict[ str, str ] ]
	files: Optional[ Dict[ str, str ] ]
	message_content: Optional[ str ]
	parts: Optional[ List[ str ] ]
	response_content: Optional[ str ]
	response_schema: Optional[ Any ]
	role: Optional[ str ]
	stream_handler: Optional[ Any ]
	tool_name: Optional[ str ]
	client: Optional[ Client ]
	chat: Optional[ Any ]
	model: Optional[ str ]
	prompt: Optional[ str ]
	temperature: Optional[ float ]
	top_percent: Optional[ float ]
	frequency_penalty: Optional[ float ]
	presence_penalty: Optional[ float ]
	max_output_tokens: Optional[ int ]
	stops: Optional[ List[ str ] ]
	store_messages: Optional[ bool ]
	stream: Optional[ bool ]
	response_format: Optional[ Any ]
	context: Optional[ List[ Dict[ str, Any ] ] ]
	instructions: Optional[ str ]
	include: Optional[ List[ str ] ]
	tool_choice: Optional[ str ]
	previous_id: Optional[ str ]
	previous_response_id: Optional[ str ]
	parallel_tools: Optional[ bool ]
	max_tools: Optional[ int ]
	tools: Optional[ List[ Any ] ]
	tool_objects: Optional[ List[ Any ] ]
	tool_settings: Optional[ Dict[ str, Any ] ]
	reasoning: Optional[ str ]
	allowed_domains: Optional[ List[ str ] ]
	vector_store_ids: Optional[ List[ str ] ]
	output_text: Optional[ str ]
	response: Optional[ Any ]
	usage: Optional[ Any ]
	
	def __init__( self, model: str='grok-4.3' ) -> None:
		"""Initialize instance.
		
		Purpose:
			Initializes xAI Grok text-generation configuration and runtime state without
			executing a provider request.
		
		Args:
			model (str): Default Grok text-generation model. Defaults to 'grok-4.3'.
		
		Returns:
			None: This method initializes object state.
		"""
		super( ).__init__( )
		self.timeout = 3600
		self.client = None
		self.chat = None
		self.model = model
		self.prompt = ''
		self.temperature = None
		self.top_percent = None
		self.frequency_penalty = 0.0
		self.presence_penalty = 0.0
		self.max_output_tokens = 0
		self.stops = [ ]
		self.store_messages = False
		self.stream = False
		self.background = False
		self.response_format = None
		self.response_schema = None
		self.context = [ ]
		self.instructions = ''
		self.include = [ ]
		self.tool_choice = ''
		self.previous_id = ''
		self.previous_response_id = ''
		self.parallel_tools = False
		self.max_tools = 0
		self.tools = [ ]
		self.tool_objects = [ ]
		self.tool_settings = { }
		self.reasoning = ''
		self.allowed_domains = [ ]
		self.vector_store_ids = [ ]
		self.output_text = ''
		self.response = None
		self.usage = None
		self.chat_values = { }
		self.parts = [ ]
		self.chunk_content = ''
		self.message_content = ''
		self.response_content = ''
		self.role = ''
		self.stream_handler = None
		self.tool_name = ''
		self.collections = cfg.GROK_COLLECTIONS.copy( )
		self.files = cfg.GROK_DOCUMENTS.copy( )

	@property
	def model_options( self ) -> List[ str ]:
		"""Get model options.
		
		Purpose:
			Returns Grok text-generation models exposed by the wrapper.
		
		Returns:
			List[str]: Available Grok model identifiers.
		"""
		return [ model for model in cfg.GROK_TEXT_MODELS if model != 'grok-build-0.1' ]

	@property
	def include_options( self ) -> List[ str ]:
		"""Get include options.
		
		Purpose:
			Returns optional xAI SDK response inclusions exposed by the wrapper.
		
		Returns:
			List[str]: Supported include values.
		"""
		return list( IncludeOptionMap )

	@property
	def tool_options( self ) -> List[ str ]:
		"""Get tool options.
		
		Purpose:
			Returns xAI server-side tools implemented by the wrapper.
		
		Returns:
			List[str]: Supported server-side tool names.
		"""
		return [ 'web_search', 'x_search', 'collections_search', 'code_execution', ]

	@property
	def choice_options( self ) -> List[ str ]:
		"""Get tool-choice options.
		
		Purpose:
			Returns xAI tool-selection modes exposed by the wrapper.
		
		Returns:
			List[str]: Supported tool-selection values.
		"""
		return [ 'auto', 'required', 'none', ]

	@property
	def format_options( self ) -> List[ str ]:
		"""Get response-format options.
		
		Purpose:
			Returns response-format selections supported by the wrapper.
		
		Returns:
			List[str]: Supported response-format values.
		"""
		return [ 'text', 'json_object', 'json_schema', ]

	@property
	def reasoning_options( self ) -> List[ str ]:
		"""Get reasoning options.
		
		Purpose:
			Lists configurable effort levels for the active model in configuration order.
		
		Returns:
			List[str]: Supported reasoning-effort values.
		"""
		model = 'grok-4.20-multi-agent-0309' if self.model == 'grok-4.20-multi-agent' else self.model
		return list( cfg.GROK_REASONING_EFFORTS.get( model, ( ) ) )

	@property
	def modality_options( self ) -> List[ str ]:
		"""Get modality options.
		
		Purpose:
			Returns the response modality supported by the Grok Chat wrapper.
		
		Returns:
			List[str]: Supported response modalities.
		"""
		return [ 'text', ]

	@property
	def media_options( self ) -> List[ str ]:
		"""Get media options.
		
		Purpose:
			Returns the media-detail selection retained by the application interface.
		
		Returns:
			List[str]: Supported media-detail selections.
		"""
		return [ 'auto', ]

	def supports_reasoning_model( self, model: str ) -> bool:
		"""Determine reasoning-model support.
		
		Purpose:
			Determines whether a required Grok model accepts an explicit reasoning-effort
			configuration.
		
		Args:
			model (str): Required Grok model identifier.
		
		Returns:
			bool: True when the model supports explicit reasoning effort.
		
		Raises:
			Error: Raised after logging a validation or processing failure.
		"""
		try:
			throw_if( 'model', model )
			if not isinstance( model, str ):
				raise TypeError( 'model must be a string.' )
			return model == 'grok-4.20-multi-agent' or model in cfg.GROK_REASONING_EFFORTS
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Chat'
			exception.method = 'supports_reasoning_model( self, **args ) -> bool:'
			Logger( ).write( exception )
			raise exception

	def build_tools( self, tools: Optional[ List[ Any ] ]=None,
		allowed_domains: Optional[ List[ str ] ]=None,
		vector_store_ids: Optional[ List[ str ] ]=None ) -> List[ Any ]:
		"""Build provider tools.
		
		Purpose:
			Builds provider-native Web Search, X Search, Collections Search, and code-execution
			tools from application selections. X Search accepts up to 20 handles in either
			an allowlist or an exclusion list. Collection search requires collection IDs.
		
		Args:
			tools (Optional[List[Any]]): Tool names, settings dictionaries with a type or native Tool objects. Defaults to None.
			allowed_domains (Optional[List[str]]): Up to five allowed Web Search domains, exclusive of exclusions. Defaults to None.
			vector_store_ids (Optional[List[str]]): Collection identifiers used by Collections
				Search. Defaults to None.
		
		Returns:
			List[Any]: Provider-ready xAI tool objects.
		
		Raises:
			Error: Raised after logging a validation or processing failure.
		"""
		try:
			if allowed_domains is not None and not isinstance( allowed_domains, list ):
				raise TypeError( 'allowed_domains must be a list.' )
			if tools is not None and not isinstance( tools, list ):
				raise TypeError( 'tools must be a list.' )
			self.tools = tools if tools is not None else [ ]
			self.allowed_domains = allowed_domains if allowed_domains is not None else [ ]
			self.vector_store_ids = vector_store_ids if vector_store_ids is not None else [ ]
			self.tool_objects = [ ]
			for selected_tool in self.tools:
				if isinstance( selected_tool, str ):
					self.tool_name = selected_tool
					self.tool_settings = { }
				elif isinstance( selected_tool, dict ):
					self.tool_settings = selected_tool.copy( )
					self.tool_name = self.tool_settings.pop( 'type', '' )
				elif isinstance( selected_tool, chat_pb2.Tool ):
					self.tool_objects.append( selected_tool )
					continue
				else:
					raise TypeError( 'Expected a tool name, settings dictionary or xAI Tool.' )

				for name, value in self.tool_settings.items( ):
					if name.startswith( 'enable_' ) and not isinstance( value, bool ):
						raise TypeError( f'{name} must be a boolean.' )

				if self.tool_name == 'web_search':
					if self.allowed_domains:
						if self.tool_settings.get( 'allowed_domains', self.allowed_domains ) != self.allowed_domains:
							raise ValueError( 'Conflicting allowed_domains selections.' )
						self.tool_settings.setdefault( 'allowed_domains', self.allowed_domains )
					if self.tool_settings.get( 'allowed_domains' ) and self.tool_settings.get( 'excluded_domains' ):
						raise ValueError( 'Web Search cannot combine allowed and excluded domains.' )
					for name in ( 'allowed_domains', 'excluded_domains' ):
						domains = self.tool_settings.get( name )
						if domains is not None:
							if not isinstance( domains, list ) or len( domains ) > 5:
								raise ValueError( f'{name} must be a list of at most five domains.' )
							for domain in domains:
								throw_if( name, domain )
								if not isinstance( domain, str ) or '/' in domain or any( c.isspace( ) for c in domain ):
									raise ValueError( f'{name} requires domain names without URLs or paths.' )
					self.tool_objects.append( web_search( **self.tool_settings ) )
				elif self.tool_name == 'x_search':
					if self.tool_settings.get( 'allowed_x_handles' ) and self.tool_settings.get( 'excluded_x_handles' ):
						raise ValueError( 'X Search cannot combine allowed and excluded handles.' )
					for name in ( 'allowed_x_handles', 'excluded_x_handles' ):
						handles = self.tool_settings.get( name )
						if handles is not None:
							if not isinstance( handles, list ) or len( handles ) > 20:
								raise ValueError( f'{name} must be a list of at most 20 handles.' )
							for handle in handles:
								throw_if( name, handle )
								if not isinstance( handle, str ) or '@' in handle or any( c.isspace( ) for c in handle ):
									raise ValueError( f'{name} requires handles without @ or whitespace.' )
					start = self.tool_settings.get( 'from_date' )
					end = self.tool_settings.get( 'to_date' )
					if any( date is not None and not isinstance( date, datetime ) for date in ( start, end ) ):
						raise TypeError( 'X Search dates must be datetime values.' )
					if start and end and start > end:
						raise ValueError( 'from_date cannot follow to_date.' )
					self.tool_objects.append( x_search( **self.tool_settings ) )
				elif self.tool_name == 'collections_search':
					ids = self.tool_settings.setdefault( 'collection_ids', self.vector_store_ids )
					throw_if( 'collection_ids', ids )
					if not isinstance( ids, list ):
						raise TypeError( 'collection_ids must be a list.' )
					for collection_id in ids:
						throw_if( 'collection_id', collection_id )
						if not isinstance( collection_id, str ) or any( c.isspace( ) for c in collection_id ):
							raise ValueError( 'Collection identifiers must be strings without whitespace.' )
					self.tool_objects.append( collections_search( **self.tool_settings ) )
				elif self.tool_name == 'code_execution':
					self.tool_objects.append( code_execution( **self.tool_settings ) )
				else:
					raise NotImplementedError( f'Unsupported tool: {self.tool_name}' )

			return self.tool_objects
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Chat'
			exception.method = 'build_tools( self, **args ) -> List[ Any ]:'
			Logger( ).write( exception )
			raise exception

	def build_response_format( self, format: Any=None, response_schema: Any=None ) -> Any:
		"""Build response format.
		
		Purpose:
			Builds the provider response-format value for plain text, JSON object, or
			schema-constrained output.
		
		Args:
			format (Any): Requested response-format selection or provider configuration. Defaults to None.
			response_schema (Any): Required dictionary or Pydantic model class for json_schema. Defaults to None.
		
		Returns:
			Any: Provider-ready response-format value or None.
		
		Raises:
			Error: Raised after logging a validation or processing failure.
		"""
		try:
			self.response_format = format
			self.response_schema = response_schema
			if self.response_format is None or self.response_format == '':
				return None

			if self.response_format == 'text':
				return None

			if self.response_format == 'json_object':
				return 'json_object'

			if self.response_format == 'json_schema':
				throw_if( 'response_schema', self.response_schema )
				if isinstance( self.response_schema, dict ):
					return chat_pb2.ResponseFormat( format_type=chat_pb2.FORMAT_TYPE_JSON_SCHEMA,
						schema=json.dumps( self.response_schema, allow_nan=False ) )
				self.response_format = self.response_schema
			if isinstance( self.response_format, chat_pb2.ResponseFormat ):
				if self.response_format.format_type == chat_pb2.FORMAT_TYPE_JSON_SCHEMA:
					throw_if( 'schema', self.response_format.schema )
				return self.response_format
			if isinstance( self.response_format, type ) and issubclass( self.response_format, BaseModel ):
				return self.response_format
			raise ValueError( 'Expected text, json_object, json_schema, an xAI ResponseFormat' )
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Chat'
			exception.method = 'build_response_format( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception

	def build_chat( self, model: str, temperature: Optional[ float ]=None,
		top_p: Optional[ float ]=None, frequency: float=0.0, presence: float=0.0,
		max_tokens: Optional[ int ]=0, stops: Optional[ List[ str ] ]=None, store: bool=False,
		include: Optional[ List[ str ] ]=None, tools: Optional[ List[ Any ] ]=None,
		allowed_domains: Optional[ List[ str ] ]=None, max_tools: int=0,
		vector_store_ids: Optional[ List[ str ] ]=None, tool_choice: Optional[ str ]='',
		is_parallel: bool=False, previous_id: Optional[ str ]='', reasoning: Optional[ str ]='',
		format: Any=None, response_schema: Any=None ) -> Any:
		"""Build provider chat.
		
		Purpose:
			Builds the xAI chat object from arguments assigned to object members and
			provider-native tool and response-format configuration.
		
		Args:
			model (str): Required Grok model identifier.
			temperature (Optional[float]): Sampling temperature from 0 to 2, or None for the model default. Defaults to None.
			top_p (Optional[float]): Nucleus sampling probability in (0, 1]. Zero or None omits top_p. Defaults to None.
			frequency (float): Compatibility parameter. Only zero is supported. Defaults to 0.0.
			presence (float): Compatibility parameter. Only zero is supported. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative token limit. Zero or None uses the provider default. Defaults to 0.
			stops (Optional[List[str]]): Nonempty stop strings for non-reasoning requests. Defaults to None.
			store (bool): Indicates whether xAI stores request messages. Defaults to False.
			include (Optional[List[str]]): Response options supported by the installed SDK. Defaults to None.
			tools (Optional[List[Any]]): Selected tools. Defaults to None.
			allowed_domains (Optional[List[str]]): Up to five allowed Web Search domains, exclusive of exclusions. Defaults to None.
			vector_store_ids (Optional[List[str]]): Collection identifiers used by Collections
				Search. Defaults to None.
			max_tools (int): Agentic turn limit, independent of call count. Zero (default) omits the limit.
			tool_choice (Optional[str]): Tool-selection mode. Defaults to ''.
			is_parallel (bool): Indicates whether parallel tool calls are enabled. Defaults to False.
			previous_id (Optional[str]): Previous stored response identifier. Defaults to ''.
			reasoning (Optional[str]): Effort supported by the selected model. Defaults to ''.
			format (Any): Response-format selection or provider configuration. Defaults to None.
			response_schema (Any): Required dictionary or Pydantic model class for json_schema. Defaults to None.
		
		Returns:
			Any: Configured xAI chat object.
		
		Raises:
			Error: Raised after logging a validation or processing failure.
		"""
		try:
			throw_if( 'model', model )
			if not isinstance( model, str ) or any( c.isspace( ) for c in model ):
				raise ValueError( 'model must be an identifier without whitespace.' )
			if model == 'grok-build-0.1':
				raise ValueError( 'grok-build-0.1 has been retired.' )
			if temperature is not None and ( type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'temperature must be between 0 and 2.' )
			if top_p is not None and ( type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'top_p must be between 0 and 1. Zero selects the provider default.' )
			for penalty in ( frequency, presence ):
				if type( penalty ) not in ( int, float ) or penalty != 0:
					raise ValueError( 'Grok does not support frequency or presence penalties. Both must be zero.' )
			if max_tokens is not None and ( type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'max_tokens must be a nonnegative integer or None.' )
			if type( max_tools ) is not int or max_tools < 0:
				raise ValueError( 'max_tools must be a nonnegative integer counting agentic turns.' )
			if not isinstance( store, bool ) or not isinstance( is_parallel, bool ):
				raise TypeError( 'store and is_parallel must be booleans.' )
			if previous_id is not None and ( not isinstance( previous_id, str ) or any( c.isspace( ) for c in previous_id ) ):
				raise ValueError( 'previous_id must be a string without whitespace.' )
			if tool_choice not in ( None, '' ) and tool_choice not in self.choice_options:
				raise ValueError( f'Unsupported tool choice: {tool_choice}' )
			if include is not None and ( not isinstance( include, list ) or any( item not in IncludeOptionMap for item in include ) ):
				raise ValueError( 'include must be a list of supported xAI response options.' )
			self.model = model
			if reasoning not in ( None, '' ) and reasoning not in self.reasoning_options:
				raise ValueError( f'{self.model} does not support reasoning effort {reasoning}.' )
			if stops is not None and not isinstance( stops, list ):
				raise TypeError( 'stops must be a list of strings.' )
			if stops:
				if self.model in ( 'grok-4.20-0309-reasoning', 'grok-4.20-reasoning' ) or ( self.reasoning_options and reasoning != 'none' ):
					raise ValueError( 'Stop sequences are unavailable while reasoning is enabled.' )
				for stop in stops:
					if not isinstance( stop, str ) or not stop:
						raise ValueError( 'Each stop must be a nonempty string.' )
			self.temperature = temperature
			self.top_percent = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_output_tokens = max_tokens
			self.stops = stops if stops is not None else [ ]
			self.store_messages = store
			self.include = include if include is not None else [ ]
			self.max_tools = max_tools
			self.tool_choice = tool_choice
			self.parallel_tools = is_parallel
			self.previous_id = previous_id
			self.previous_response_id = previous_id
			self.reasoning = reasoning
			self.response_format = self.build_response_format( format, response_schema )
			self.build_tools( tools, allowed_domains, vector_store_ids )
			if self.tool_choice == 'required' and not self.tool_objects:
				raise ValueError( 'A required tool choice needs at least one tool.' )
			self.chat_values = { 'model': self.model, 'store_messages': self.store_messages, }

			if self.temperature is not None:
				self.chat_values[ 'temperature' ] = self.temperature
			
			if self.top_percent:
				self.chat_values[ 'top_p' ] = self.top_percent
				
			if self.max_output_tokens:
				self.chat_values[ 'max_tokens' ] = self.max_output_tokens
			
			if self.stops:
				self.chat_values[ 'stop' ] = self.stops
			
			if self.include:
				self.chat_values[ 'include' ] = self.include
			
			if self.tool_objects:
				self.chat_values[ 'tools' ] = self.tool_objects
			
			if self.max_tools > 0:
				self.chat_values[ 'max_turns' ] = self.max_tools
			
			if self.tool_choice:
				self.chat_values[ 'tool_choice' ] = self.tool_choice
			
			if self.tool_objects:
				self.chat_values[ 'parallel_tool_calls' ] = self.parallel_tools
			
			if self.previous_response_id:
				self.chat_values[ 'previous_response_id' ] = self.previous_response_id
			
			if self.reasoning:
				self.chat_values[ 'reasoning_effort' ] = self.reasoning
			
			if self.response_format is not None:
				self.chat_values[ 'response_format' ] = self.response_format
			
			self.client = Client( api_key=self.api_key, timeout=self.timeout, )
			self.chat = self.client.chat.create( **self.chat_values )
			return self.chat
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Chat'
			exception.method = 'build_chat( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception

	def append_context( self, context: Optional[ List[ Dict[ str, Any ] ] ]=None ) -> None:
		"""Append conversation context.
		
		Purpose:
			Appends valid system, user, and assistant history messages to the current xAI chat.
		
		Args:
			context (Optional[List[Dict[str, Any]]]): System, user or assistant text messages. Defaults to None.
		
		Returns:
			None: This method updates the current chat.
		
		Raises:
			Error: Raised after logging a validation or processing failure.
		"""
		try:
			if context is not None and not isinstance( context, list ):
				raise TypeError( 'context must be a list of messages.' )
			self.context = context if context is not None else [ ]
			for item in self.context:
				if not isinstance( item, dict ) or item.get( 'role' ) not in ( 'system', 'user', 'assistant' ):
					raise ValueError( 'Expected a system, user or assistant message.' )
				if not isinstance( item.get( 'content' ), str ):
					raise TypeError( 'Message content must be text.' )
				throw_if( 'content', item[ 'content' ] )

			for item in self.context:
				self.role = item[ 'role' ]
				self.message_content = item[ 'content' ]
				if self.role == 'system':
					self.chat.append( system( self.message_content ) )
				elif self.role == 'user':
					self.chat.append( user( self.message_content ) )
				else:
					self.chat.append( assistant( self.message_content ) )
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Chat'
			exception.method = 'append_context( self, **args ) -> None:'
			Logger( ).write( exception )
			raise exception

	def get_output_text( self ) -> str:
		"""Get output text.
		
		Purpose:
			Extracts generated text from the latest xAI response.
		
		Returns:
			str: Generated response text or an empty string.
		
		Raises:
			Error: Raised after logging a validation or processing failure.
		"""
		try:
			self.output_text = ''
			if self.response is None:
				return self.output_text
			
			self.response_content = self.response.content
			if self.response_content:
				self.output_text = self.response_content
			
			return self.output_text
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Chat'
			exception.method = 'get_output_text( self ) -> str:'
			Logger( ).write( exception )
			raise exception

	def generate_text( self, prompt: str, model: str, temperature: Optional[ float ]=None,
		format: Any=None, top_p: Optional[ float ]=None, frequency: float=0.0,
		presence: float=0.0, max_tokens: Optional[ int ]=0, stops: Optional[ List[ str ] ]=None,
		store: bool=False, stream: bool=False, instruct: Optional[ str ]='',
		reasoning: Optional[ str ]='', include: Optional[ List[ str ] ]=None,
		tools: Optional[ List[ Any ] ]=None, allowed_domains: Optional[ List[ str ] ]=None,
		previous_id: Optional[ str ]='', tool_choice: Optional[ str ]='', is_parallel: bool=False,
		context: Optional[ List[ Dict[ str, Any ] ] ]=None,
		vector_store_ids: Optional[ List[ str ] ]=None, max_tools: int=0,
		response_schema: Any=None, stream_handler: Any=None, background: bool=False ) -> str:
		"""Generate text.
		
		Purpose:
			Executes synchronous or streaming Grok text generation using a required prompt,
			required model, optional conversation history, provider-native server-side tools,
			stored-response continuation, structured output, and reasoning configuration.
			A previous response ID takes precedence over local history. The chat builder
			validates the model and generation settings before creating the SDK request.
		
		Args:
			prompt (str): Required user prompt.
			model (str): Required Grok model identifier.
			temperature (Optional[float]): Sampling temperature from 0 to 2, or None for the model default. Defaults to None.
			format (Any): Response-format selection or provider configuration. Defaults to None.
			top_p (Optional[float]): Nucleus sampling probability in (0, 1]. Zero or None omits top_p. Defaults to None.
			frequency (float): Compatibility parameter. Only zero is supported. Defaults to 0.0.
			presence (float): Compatibility parameter. Only zero is supported. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative token limit. Zero or None uses the provider default. Defaults to 0.
			stops (Optional[List[str]]): Nonempty stop strings for non-reasoning requests. Defaults to None.
			store (bool): Indicates whether xAI stores request messages. Defaults to False.
			stream (bool): Indicates whether streaming is enabled. Defaults to False.
			instruct (Optional[str]): Optional system instruction. Defaults to ''.
			reasoning (Optional[str]): Effort supported by the selected model. Defaults to ''.
			include (Optional[List[str]]): Response options supported by the installed SDK. Defaults to None.
			tools (Optional[List[Any]]): Selected server-side tools. Defaults to None.
			allowed_domains (Optional[List[str]]): Up to five allowed Web Search domains, exclusive of exclusions. Defaults to None.
			previous_id (Optional[str]): Previous stored response identifier. Defaults to ''.
			tool_choice (Optional[str]): Tool-selection mode. Defaults to ''.
			is_parallel (bool): Indicates whether parallel tool calls are enabled. Defaults to False.
			context (Optional[List[Dict[str, Any]]]): System, user or assistant text messages. Defaults to None.
			vector_store_ids (Optional[List[str]]): Collection identifiers used by Collections
				Search. Defaults to None.
			max_tools (int): Agentic turn limit, independent of call count. Zero (default) omits the limit.
			response_schema (Any): Required dictionary or Pydantic model class for json_schema. Defaults to None.
			background (bool): Only False is supported by synchronous and streaming chat. Defaults to False.
			stream_handler (Any): Optional callable receiving each streaming text delta. Defaults to None.
		
		Returns:
			str: Generated response text.
		
		Raises:
			Error: Raised after logging a validation or processing failure.
		"""
		try:
			throw_if( 'prompt', prompt )
			if not isinstance( prompt, str ):
				raise TypeError( 'prompt must be text.' )
			if not isinstance( stream, bool ) or not isinstance( background, bool ):
				raise TypeError( 'stream and background must be booleans.' )
			if background:
				raise NotImplementedError( 'generate_text returns foreground text and does not accept deferred requests.' )
			if instruct is not None and not isinstance( instruct, str ):
				raise TypeError( 'instruct must be text or None.' )
			if stream_handler is not None and not callable( stream_handler ):
				raise TypeError( 'stream_handler must be callable.' )
			self.background = background
			self.prompt = prompt
			self.stream = stream
			self.instructions = instruct
			self.stream_handler = stream_handler
			self.context = [ ]
			self.chunk_content = ''
			self.response_content = ''
			self.response = None
			self.output_text = ''
			self.usage = None
			self.parts = [ ]
			self.chat = self.build_chat( model=model, temperature=temperature, top_p=top_p,
				frequency=frequency, presence=presence, max_tokens=max_tokens, stops=stops, store=store,
				include=include, tools=tools, allowed_domains=allowed_domains, max_tools=max_tools,
				vector_store_ids=vector_store_ids, tool_choice=tool_choice, is_parallel=is_parallel,
				previous_id=previous_id, reasoning=reasoning, format=format, response_schema=response_schema )
			if self.instructions:
				self.chat.append( system( self.instructions ) )
			
			if not self.previous_response_id:
				self.append_context( context )
			
			self.chat.append( user( self.prompt ) )
			if self.stream:
				for response, chunk in self.chat.stream( ):
					self.response = response
					self.chunk_content = chunk.content
					
					if not self.chunk_content:
						continue
					self.parts.append( self.chunk_content )
					if self.stream_handler is not None:
						self.stream_handler( self.chunk_content )
				
				self.output_text = ''.join( self.parts )
			else:
				self.response = self.chat.sample( )

			if self.response is None:
				raise RuntimeError( 'xAI returned no chat response.' )
			self.previous_id = ( self.response.id or '' ) if self.store_messages else ''
			self.previous_response_id = self.previous_id
			if not self.output_text:
				return self.get_output_text( )
			return self.output_text
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Chat'
			exception.method = 'generate_text( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def get_usage( self ) -> Any:
		"""Get usage.
		
		Purpose:
			Returns usage metadata from the latest xAI response.
		
		Returns:
			Any: Provider usage metadata or None when unavailable.
		
		Raises:
			Error: Raised after logging a validation or processing failure.
		"""
		try:
			if self.response is None:
				return None
			
			self.usage = self.response.usage
			return self.usage
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Chat'
			exception.method = 'get_usage( self ) -> Any:'
			Logger( ).write( exception )
			raise exception

	def __dir__( self ) -> List[ str ]:
		"""Return member names.
		
		Purpose:
			Returns public members exposed by the Grok Chat wrapper.
		
		Returns:
			List[str]: Public member names.
		"""
		return [ 'api_key', 'base_url', 'timeout', 'client', 'chat', 'model', 'prompt',
			'temperature', 'top_percent', 'frequency_penalty', 'presence_penalty',
			'max_output_tokens', 'stops', 'store_messages', 'stream', 'response_format',
			'response_schema', 'context', 'instructions', 'include', 'tool_choice', 'previous_id',
			'previous_response_id', 'parallel_tools', 'max_tools', 'tools', 'tool_objects',
			'background', 'chat_values', 'chunk_content', 'message_content', 'parts', 'response_content',
			'role', 'stream_handler', 'tool_name', 'tool_settings', 'content', 'messages', 'stores',
			'reasoning', 'allowed_domains', 'vector_store_ids', 'output_text', 'response', 'usage',
			'collections', 'files', 'model_options', 'include_options', 'tool_options',
			'choice_options', 'format_options', 'reasoning_options', 'modality_options',
			'media_options', 'supports_reasoning_model', 'build_tools', 'build_response_format',
			'build_chat', 'append_context', 'get_output_text', 'generate_text', 'get_usage', ]

class Images( Grok ):
	"""Provide Grok image workflow support.
	
	Purpose:
		Provides image generation, image editing, and image analysis through the xAI Python
		SDK. The class assigns accepted arguments to object members, constructs provider-native
		image or multimodal-chat requests, executes the selected operation, and extracts image
		URLs, decoded image bytes, or analysis text from provider responses.
	
	Attributes:
		client (Optional[Client]): xAI SDK client.
		chat (Any): Multimodal chat used for image analysis.
		model (str): Grok model used by the current operation.
		prompt (str): Prompt used by the current operation.
		number (int): Image count from 1 to 10.
		aspect_ratio (str): Requested output-image aspect ratio.
		image_path (str): Local source-image path.
		image_url (str): Provider-ready source-image URL or data URI.
		detail (str): Image-detail level used for analysis.
		response (Any): Latest xAI response.
		output (Any): Extracted image output or collection of outputs.
		output_text (str): Text extracted from an image-analysis response.
		encoded_image (str): Base64 payload used in a local image URL.
		file_path (str): Source image path on disk.
		image_data (bytes): Unencoded bytes of the source image.
		image_response (Any): Individual image result currently being decoded.
		mime_type (str): Media type inferred from the file extension.
		outputs (List[Any]): Decoded batch results in provider order.
		quality (str): Requested rendering quality.
		request (Dict[str, Any]): Arguments for the current SDK operation.
		resolution (str): Requested image resolution.
		response_content (str): Text received from the native chat response.
		response_format (str): Requested output representation.
		suffix (str): Lowercase file extension used for MIME lookup.
		timeout (float): Request deadline in seconds.
	"""
	encoded_image: Optional[ str ]
	file_path: Optional[ str ]
	image_data: Optional[ bytes ]
	image_response: Optional[ Any ]
	mime_type: Optional[ str ]
	outputs: Optional[ List[ Any ] ]
	response_content: Optional[ str ]
	response_format: Optional[ str ]
	suffix: Optional[ str ]
	client: Optional[ Client ]
	chat: Optional[ Any ]
	model: Optional[ str ]
	prompt: Optional[ str ]
	number: Optional[ int ]
	aspect_ratio: Optional[ str ]
	image_path: Optional[ str ]
	image_url: Optional[ str ]
	detail: Optional[ str ]
	response: Optional[ Any ]
	output: Optional[ Any ]
	output_text: Optional[ str ]
	resolution: Optional[ str ]
	quality: Optional[ str ]
	request: Optional[ Dict[ str, Any ] ]
	
	def __init__( self, model: str='grok-imagine-image' ) -> None:
		"""Initialize instance.
		
		Purpose:
			Initializes Grok image configuration and runtime state without executing a provider
			request.
		
		Args:
			model (str): Default Grok image-generation model. Defaults to 'grok-imagine-image'.
		
		Returns:
			None: This method initializes object state.
		"""
		super( ).__init__( )
		self.timeout = 3600
		self.client = None
		self.chat = None
		self.model = model
		self.prompt = ''
		self.number = 1
		self.aspect_ratio = 'auto'
		self.image_path = ''
		self.image_url = ''
		self.file_path = ''
		self.detail = 'auto'
		self.response = None
		self.output = None
		self.output_text = ''
		self.outputs = [ ]
		self.encoded_image = ''
		self.mime_type = ''
		self.image_data = b''
		self.response_content = ''
		self.response_format = 'url'
		self.resolution = 'auto'
		self.quality = 'auto'
		self.request = { }
		self.suffix = ''
		self.image_response = None

	@property
	def model_options( self ) -> List[ str ]:
		"""Get image-generation model options.
		
		Purpose:
			Returns Grok models exposed for image generation and editing.
		
		Returns:
			List[str]: Supported Grok image model identifiers.
		"""
		return cfg.GROK_GENERATION.copy( )

	@property
	def analysis_model_options( self ) -> List[ str ]:
		"""Get image-analysis model options.
		
		Purpose:
			Returns Grok multimodal models exposed for image understanding.
		
		Returns:
			List[str]: Supported Grok image-analysis model identifiers.
		"""
		return cfg.GROK_ANALYSIS.copy( )

	@property
	def aspect_options( self ) -> List[ str ]:
		"""Get aspect-ratio options.
		
		Purpose:
			Returns output-image aspect ratios exposed by the wrapper.
		
		Returns:
			List[str]: Supported aspect-ratio values.
		"""
		return [ 'auto', '1:1', '16:9', '9:16', '4:3', '3:4', '3:2', '2:3', '2:1', '1:2', '19.5:9',
			'9:19.5', '20:9', '9:20', ]

	@property
	def size_options( self ) -> List[ str ]:
		"""Get image-size options.
		
		Purpose:
			Returns an automatic size selection because the xAI Python SDK image request does
			not expose an independent pixel-size parameter.
		
		Returns:
			List[str]: Available image-size selections.
		"""
		return [ 'auto', '1k', '2k', ]

	@property
	def quality_options( self ) -> List[ str ]:
		"""Get image-quality options.
		
		Purpose:
			Returns model-based quality selections exposed by the application.
		
		Returns:
			List[str]: Available image-quality selections.
		"""
		return [ 'auto', 'low', 'medium', ]

	@property
	def style_options( self ) -> List[ str ]:
		"""Get image-style options.
		
		Purpose:
			Returns an empty collection because xAI image style is controlled through the
			prompt rather than a separate request argument.
		
		Returns:
			List[str]: Empty style-option collection.
		"""
		return [ ]

	@property
	def format_options( self ) -> List[ str ]:
		"""Get response-format options.
		
		Purpose:
			Returns image response representations that may be returned by the xAI SDK.
		
		Returns:
			List[str]: Supported response representations.
		"""
		return [ 'url', 'b64_json', ]

	@property
	def mime_options( self ) -> List[ str ]:
		"""Get source-image MIME-type options.
		
		Purpose:
			Returns MIME types supported for local source images converted to data URIs.
		
		Returns:
			List[str]: Supported source-image MIME types.
		"""
		return [ 'image/jpeg', 'image/png', 'image/webp', ]

	@property
	def detail_options( self ) -> List[ str ]:
		"""Get image-detail options.
		
		Purpose:
			Returns multimodal image-detail levels exposed for image analysis.
		
		Returns:
			List[str]: Supported image-detail values.
		"""
		return [ 'auto', 'low', 'high', ]

	@property
	def modality_options( self ) -> List[ str ]:
		"""Get response-modality options.
		
		Purpose:
			Returns image and text modalities represented by the wrapper operations.
		
		Returns:
			List[str]: Supported modality values.
		"""
		return [ 'image', 'text', ]

	@property
	def include_options( self ) -> List[ str ]:
		"""Get include options.
		
		Purpose:
			Returns an empty collection because xAI image operations do not use response include
			paths.
		
		Returns:
			List[str]: Empty include-option collection.
		"""
		return [ ]

	@property
	def tool_options( self ) -> List[ str ]:
		"""Get tool options.
		
		Purpose:
			Returns an empty collection because direct xAI image operations do not use chat
			server-side tools.
		
		Returns:
			List[str]: Empty tool-option collection.
		"""
		return [ ]

	@property
	def choice_options( self ) -> List[ str ]:
		"""Get tool-choice options.
		
		Purpose:
			Returns an empty collection because direct xAI image operations do not use tool
			selection.
		
		Returns:
			List[str]: Empty tool-choice collection.
		"""
		return [ ]

	@property
	def reasoning_options( self ) -> List[ str ]:
		"""Get reasoning options.
		
		Purpose:
			Returns an empty collection because image-generation reasoning is managed by the
			selected image model.
		
		Returns:
			List[str]: Empty reasoning-option collection.
		"""
		return [ ]

	def get_mime_type( self, path: str ) -> str:
		"""Get image MIME type.
		
		Purpose:
			Determines the MIME type of a required local source image from its file extension.
		
		Args:
			path (str): Required local image path.
		
		Returns:
			str: Source-image MIME type.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			throw_if( 'path', path )
			if not isinstance( path, ( str, Path ) ):
				raise TypeError( 'path must be a local image path.' )
			self.image_path = path
			self.suffix = Path( self.image_path ).suffix.lower( )
			if self.suffix in [ '.jpg', '.jpeg', ]:
				self.mime_type = 'image/jpeg'
			elif self.suffix == '.png':
				self.mime_type = 'image/png'
			elif self.suffix == '.webp':
				self.mime_type = 'image/webp'
			else:
				self.mime_type = ''
			
			throw_if( 'mime_type', self.mime_type )
			return self.mime_type
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Images'
			exception.method = 'get_mime_type( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def build_image_url( self, path: str ) -> str:
		"""Build source-image data URI.
		
		Purpose:
			Reads a required local source image and converts it into a provider-ready base64
			data URI.
		
		Args:
			path (str): Required local image path.
		
		Returns:
			str: Provider-ready image data URI.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			self.mime_type = self.get_mime_type( path )
			self.file_path = self.image_path
			with open( self.image_path, 'rb' ) as source:
				self.image_data = source.read( )

			throw_if( 'image_data', self.image_data )
			self.encoded_image = base64.b64encode( self.image_data ).decode( 'utf-8' )
			self.image_url = f'data:{self.mime_type};base64,{self.encoded_image}'
			return self.image_url
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Images'
			exception.method = 'build_image_url( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def extract_image_output( self, response: Any ) -> Any:
		"""Extract image output.
		
		Purpose:
			Extracts an image URL or decoded image bytes from a required xAI image response.
		
		Args:
			response (Any): Required xAI image response.
		
		Returns:
			Any: Image URL or decoded image bytes according to the selected response format.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			throw_if( 'response', response )
			self.image_response = response
			if self.response_format == 'b64_json':
				self.output = self.image_response.image
				throw_if( 'image_data', self.output )
			elif self.response_format == 'url':
				self.output = self.image_response.url
				throw_if( 'image_url', self.output )
			else:
				raise ValueError( 'response_format must be url or b64_json.' )
			return self.output
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Images'
			exception.method = 'extract_image_output( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception

	def generate( self, prompt: str, model: str, number: int=1, aspect_ratio: str='auto',
		resolution: str='auto', quality: str='auto', response_format: str='url' ) -> Any:
		"""Generate images.
		
		Purpose:
			Generates one or more images from a required prompt using a required Grok image
			model and optional output aspect ratio.
		
		Args:
			prompt (str): Required image-generation prompt.
			model (str): Required Grok image model.
			number (int): Image count from 1 to 10. Defaults to 1.
			resolution (str): Use 1k, 2k or auto for provider defaults. Defaults to 'auto'.
			quality (str): Use low or medium with grok-imagine-image-2.0, or auto to use provider settings. Defaults to 'auto'.
			response_format (str): Use 'url' for URLs or 'b64_json' for decoded bytes. Defaults to 'url'.
			aspect_ratio (str): Output-image aspect ratio. Defaults to 'auto'.
		
		Returns:
			Any: A URL string, decoded bytes or a list of these results in request order.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			self.prompt = prompt
			self.model = model
			self.image_path = ''
			self.file_path = ''
			self.image_url = ''
			self.number = number
			self.aspect_ratio = aspect_ratio
			self.resolution = resolution
			self.quality = quality
			self.response_format = response_format
			return self.sample_images( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Images'
			exception.method = 'generate( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception

	def analyze( self, prompt: str, path: str, model: str, detail: str='auto' ) -> str:
		"""Analyze an image.
		
		Purpose:
			Analyzes a required local image using a required Grok multimodal model and returns
			the generated textual analysis.
		
		Args:
			prompt (str): Required image-analysis prompt.
			path (str): Required local image path.
			model (str): Required Grok multimodal model.
			detail (str): Image-detail level. Defaults to 'auto'.
		
		Returns:
			str: Generated image-analysis text.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'path', path )
			throw_if( 'model', model )
			if not isinstance( prompt, str ) or model not in self.analysis_model_options:
				raise ValueError( 'Image analysis requires text and a configured vision model.' )
			if detail not in self.detail_options:
				raise ValueError( 'detail must be auto, low or high.' )
			if not isinstance( path, ( str, Path ) ) or Path( path ).stat( ).st_size > 25 * 1024 * 1024:
				raise ValueError( 'Image analysis requires a local image of at most 25 MiB.' )
			self.prompt = prompt
			self.image_path = path
			self.file_path = path
			self.model = model
			self.detail = detail
			self.image_url = self.build_image_url( self.image_path )
			self.client = Client( api_key=self.api_key, timeout=self.timeout, )
			self.chat = self.client.chat.create( model=self.model, )
			self.chat.append( user( self.prompt, image( self.image_url, detail=self.detail, ), ) )
			self.response = self.chat.sample( )
			self.response_content = self.response.content
			self.output_text = self.response_content or ''
			return self.output_text
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Images'
			exception.method = 'analyze( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def edit( self, prompt: str, model: str, path: str='', image_url: str='',
		aspect_ratio: str='auto', number: int=1, resolution: str='auto',
		quality: str='auto', response_format: str='url' ) -> Any:
		"""Edit an image.
		
		Purpose:
			Edits a required source image using a required prompt and Grok image model. The
			source may be supplied as a local path or public image URL.
		
		Args:
			prompt (str): Required image-editing instruction.
			model (str): Required Grok image model.
			path (str): Optional local source-image path. Defaults to ''.
			image_url (str): Public HTTP(S) URL or base64 image data URI, exclusive of path. Defaults to ''.
			resolution (str): Use 1k, 2k or auto for provider defaults. Defaults to 'auto'.
			quality (str): Use low or medium with grok-imagine-image-2.0, or auto to use provider settings. Defaults to 'auto'.
			response_format (str): Use 'url' for URLs or 'b64_json' for decoded bytes. Defaults to 'url'.
			aspect_ratio (str): Optional output-image aspect ratio. Defaults to 'auto'.
			number (int): Number of edited images from 1 to 10. Defaults to 1.
		
		Returns:
			Any: A URL string, decoded bytes or a list of these results in request order.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			if not isinstance( path, ( str, Path ) ) or not isinstance( image_url, str ):
				raise TypeError( 'Expected a local path or an image URL.' )
			if bool( path ) == bool( image_url ):
				raise ValueError( 'Provide exactly one of path or image_url.' )
			if image_url:
				if image_url.startswith( 'data:' ):
					header, _, data = image_url.partition( ',' )
					if header not in [ f'data:{mime};base64' for mime in self.mime_options ]:
						raise ValueError( 'Expected an image data URI with base64 encoding.' )
					throw_if( 'image_data', base64.b64decode( data, validate=True ) )
				else:
					address = urlsplit( image_url )
					if address.scheme not in ( 'http', 'https' ) or not address.hostname or any( c.isspace( ) for c in image_url ):
						raise ValueError( 'Expected a public HTTP or HTTPS image URL.' )
			self.prompt = prompt
			self.model = model
			self.image_path = path
			self.file_path = path
			self.image_url = image_url
			self.aspect_ratio = aspect_ratio
			self.number = number
			if not self.image_url:
				self.image_url = self.build_image_url( self.image_path )
			self.resolution = resolution
			self.quality = quality
			self.response_format = response_format
			return self.sample_images( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Images'
			exception.method = 'edit( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception

	def sample_images( self ) -> Any:
		"""Submit the configured image request.

		Purpose:
			Apply the same output constraints and native SDK sampling behavior to generation
			and editing. An image URL selects editing.

		Returns:
			Any: A URL or decoded image bytes for one result, or a list for a batch.

		Raises:
			Error: Raised after logging invalid image settings or a sampling failure.
		"""
		try:
			if not isinstance( self.prompt, str ) or not self.prompt or self.model not in self.model_options:
				raise ValueError( 'Expected a text prompt and a configured Grok image model.' )
			if type( self.number ) is not int or not 1 <= self.number <= 10:
				raise ValueError( 'number must be an integer from 1 to 10.' )
			if self.aspect_ratio not in self.aspect_options or self.resolution not in self.size_options:
				raise ValueError( 'Unsupported image aspect ratio or resolution.' )
			if self.quality not in self.quality_options or ( self.quality != 'auto' and self.model != 'grok-imagine-image-2.0' ):
				raise ValueError( 'Only grok-imagine-image-2.0 supports explicit low or medium quality.' )
			if self.response_format not in self.format_options:
				raise ValueError( 'response_format must be url or b64_json.' )
			self.response = None
			self.output = None
			self.outputs = [ ]
			self.request = { 'prompt': self.prompt, 'model': self.model }
			if self.aspect_ratio != 'auto':
				self.request[ 'aspect_ratio' ] = self.aspect_ratio
			if self.resolution != 'auto':
				self.request[ 'resolution' ] = self.resolution
			if self.quality != 'auto':
				self.request[ 'quality' ] = self.quality
			if self.response_format == 'b64_json':
				self.request[ 'image_format' ] = 'base64'
			if self.image_url:
				self.request[ 'image_url' ] = self.image_url
			self.client = Client( api_key=self.api_key, timeout=self.timeout )
			if self.number > 1:
				self.request[ 'n' ] = self.number
				self.response = self.client.image.sample_batch( **self.request )
				self.outputs = [ self.extract_image_output( item ) for item in self.response ]
				self.output = self.outputs
				return self.output

			self.response = self.client.image.sample( **self.request )
			return self.extract_image_output( self.response )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Images'
			exception.method = 'sample_images( self ) -> Any:'
			Logger( ).write( exception )
			raise exception

	def __dir__( self ) -> List[ str ]:
		"""Return member names.
		
		Purpose:
			Returns public members exposed by the Grok Images wrapper.
		
		Returns:
			List[str]: Public member names.
		"""
		return [ 'api_key', 'base_url', 'timeout', 'client', 'chat', 'model', 'prompt', 'number',
			'aspect_ratio', 'image_path', 'image_url', 'file_path', 'detail', 'response', 'output',
			'image_response', 'encoded_image', 'response_content', 'suffix', 'resolution', 'request',
			'response_format', 'image_data', 'quality', 'outputs', 'output_text', 'mime_type', 'model_options', 'analysis_model_options',
			'aspect_options', 'size_options', 'quality_options', 'style_options', 'format_options',
			'mime_options', 'detail_options', 'modality_options', 'include_options',
			'tool_options', 'choice_options', 'reasoning_options', 'get_mime_type',
			'build_image_url', 'sample_images', 'extract_image_output', 'generate', 'analyze', 'edit', ]

class Files( Grok ):
	"""Provide xAI file-management and file-analysis workflows.
	
	Purpose:
		Provides file upload, listing, retrieval, content download, deletion, summarization,
		question answering, and file surveying through the xAI Files and Chat APIs. The class
		assigns accepted arguments to object members before constructing provider requests and
		returns stable application-facing metadata, content, and generated text.
	
	Attributes:
		client (Optional[Client]): xAI SDK client used for file-enabled chat requests.
		api_key (str): xAI API key.
		base_url (str): xAI REST API base URL.
		file_path (str): Local file path used by the current operation.
		file_name (str): Filename assigned during upload.
		file_id (str): xAI file identifier used by the current operation.
		file_ids (List[str]): File identifiers retained by the wrapper.
		purpose (str): Compatibility purpose value stored with uploaded files.
		expires_after (int): Optional file-expiration duration in seconds.
		model (str): Grok model used for file analysis.
		prompt (str): Prompt used by the current file-analysis request.
		instructions (str): Optional system instruction.
		temperature (Optional[float]): Sampling temperature from 0 to 2, or None for the model default.
		top_percent (Optional[float]): Nucleus probability in (0, 1]. Zero or None omits top_p.
		frequency_penalty (float): Compatibility parameter. Only zero is supported.
		presence_penalty (float): Compatibility parameter. Only zero is supported.
		max_output_tokens (Optional[int]): Nonnegative token limit. Zero or None uses the provider default.
		store_messages (bool): Indicates whether xAI stores chat messages.
		stream (bool): Indicates whether response streaming is enabled.
		include (List[str]): Optional xAI streaming inclusions.
		previous_id (str): Previous stored response identifier.
		response (Any): Latest provider response.
		file_content (Any): Latest downloaded file content.
		output_text (str): Text extracted from the latest file-analysis response.
		limit (int): Page size from 1 to 100 requested by a list operation.
		pagination_token (str): Pagination token supplied to a list operation.
		next_token (str): Pagination token returned by the latest list operation.
		documents (Dict[str, str]): Configured document labels mapped to file identifiers.
		chat (Any): Native chat session for the active request.
		chat_values (Dict[str, Any]): Keyword arguments for native chat creation.
		chunk_content (str): Latest incremental text from a streaming response.
		content_text (str): Text extracted from the downloaded document.
		download_format (str): File download format preference.
		file_data (List[Dict[str, Any]]): Unmodified records from the latest listing.
		headers (Dict[str, str]): Authorization headers for the current request.
		max_chars (int): Preview length limit, with zero requesting full text.
		metadata (Dict[str, Any]): Metadata of the selected file.
		params (Dict[str, Any]): Query or form fields for the current HTTP request.
		parts (List[str]): Streamed text fragments in arrival order.
		payload (Dict[str, Any]): JSON response for the latest file list.
		preview (str): Text presented by the file survey.
		previous_response_id (str): Identifier for continuing a stored conversation.
		query_text (str): Question to answer using the selected document.
		response_content (str): Text received from the native chat response.
		results (List[Dict[str, Any]]): Normalized records from the latest page.
		stream_handler (Any): Optional callback receiving each text delta.
		timeout (float): Request deadline in seconds.
	"""
	chat: Optional[ Any ]
	chat_values: Optional[ Dict[ str, Any ] ]
	chunk_content: Optional[ str ]
	content_text: Optional[ str ]
	download_format: Optional[ str ]
	file_data: Optional[ List[ Dict[ str, Any ] ] ]
	headers: Optional[ Dict[ str, str ] ]
	max_chars: Optional[ int ]
	metadata: Optional[ Dict[ str, Any ] ]
	params: Optional[ Dict[ str, Any ] ]
	parts: Optional[ List[ str ] ]
	payload: Optional[ Dict[ str, Any ] ]
	preview: Optional[ str ]
	previous_response_id: Optional[ str ]
	query_text: Optional[ str ]
	response_content: Optional[ str ]
	results: Optional[ List[ Dict[ str, Any ] ] ]
	stream_handler: Optional[ Any ]
	client: Optional[ Client ]
	api_key: Optional[ str ]
	base_url: Optional[ str ]
	file_path: Optional[ str ]
	file_name: Optional[ str ]
	file_id: Optional[ str ]
	file_ids: Optional[ List[ str ] ]
	purpose: Optional[ str ]
	expires_after: Optional[ int ]
	model: Optional[ str ]
	prompt: Optional[ str ]
	instructions: Optional[ str ]
	temperature: Optional[ float ]
	top_percent: Optional[ float ]
	frequency_penalty: Optional[ float ]
	presence_penalty: Optional[ float ]
	max_output_tokens: Optional[ int ]
	store_messages: Optional[ bool ]
	stream: Optional[ bool ]
	include: Optional[ List[ str ] ]
	previous_id: Optional[ str ]
	response: Optional[ Any ]
	file_content: Optional[ Any ]
	output_text: Optional[ str ]
	limit: Optional[ int ]
	pagination_token: Optional[ str ]
	next_token: Optional[ str ]
	documents: Optional[ Dict[ str, str ] ]
	
	def __init__( self, model: str='grok-4.3' ) -> None:
		"""Initialize instance.
		
		Purpose:
			Initializes xAI file-management and file-analysis state without executing a
			provider request.
		
		Args:
			model (str): Default Grok model used for file analysis. Defaults to 'grok-4.3'.
		
		Returns:
			None: This method initializes object state.
		"""
		super( ).__init__( )
		# The inherited content field shadows Files.content( file_id ).
		del self.content
		self.timeout = 3600
		self.client = None
		self.chat = None
		self.file_path = ''
		self.file_name = ''
		self.file_id = ''
		self.file_ids = [ ]
		self.purpose = 'assistants'
		self.expires_after = 0
		self.model = model
		self.prompt = ''
		self.instructions = ''
		self.temperature = None
		self.top_percent = None
		self.frequency_penalty = 0.0
		self.presence_penalty = 0.0
		self.max_output_tokens = 0
		self.store_messages = False
		self.stream = False
		self.include = [ ]
		self.previous_id = ''
		self.previous_response_id = ''
		self.response = None
		self.file_content = None
		self.output_text = ''
		self.limit = 100
		self.pagination_token = ''
		self.next_token = ''
		self.download_format = ''
		self.params = { }
		self.headers = { }
		self.metadata = { }
		self.results = [ ]
		self.parts = [ ]
		self.chunk_content = ''
		self.content_text = ''
		self.file_data = [ ]
		self.max_chars = 4000
		self.payload = { }
		self.preview = ''
		self.query_text = ''
		self.response_content = ''
		self.stream_handler = None
		self.chat_values = { }
		self.documents = cfg.GROK_DOCUMENTS.copy( )

	@property
	def model_options( self ) -> List[ str ]:
		"""Get file-analysis model options.
		
		Purpose:
			Returns Grok models exposed for file summarization and question answering.
		
		Returns:
			List[str]: Supported Grok model identifiers.
		"""
		return [ model for model in cfg.GROK_TEXT_MODELS if model != 'grok-build-0.1' ]

	@property
	def purpose_options( self ) -> List[ str ]:
		"""Get file-purpose options.
		
		Purpose:
			Returns compatibility purpose values accepted and stored by the xAI Files API.
		
		Returns:
			List[str]: Available file-purpose values.
		"""
		return [ 'assistants', 'batch', 'fine-tune', 'user_data', ]

	@property
	def format_options( self ) -> List[ str ]:
		"""Get output-format options.
		
		Purpose:
			Returns the textual output format implemented by file-analysis workflows.
		
		Returns:
			List[str]: Supported output formats.
		"""
		return [ 'text', ]

	@property
	def tool_options( self ) -> List[ str ]:
		"""Get tool options.
		
		Purpose:
			Returns server-side tools that may be used with file-enabled chat requests.
		
		Returns:
			List[str]: Supported server-side tool names.
		"""
		return [ 'code_execution', ]

	@property
	def include_options( self ) -> List[ str ]:
		"""Get include options.
		
		Purpose:
			Lists response inclusions accepted by the native file chat client.
		
		Returns:
			List[str]: Supported include values.
		"""
		return list( IncludeOptionMap )

	def get_headers( self ) -> Dict[ str, str ]:
		"""Get request headers.
		
		Purpose:
			Builds authentication headers for xAI Files API requests.
		
		Returns:
			Dict[str, str]: Provider request headers.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			self.headers = { 'Authorization': f'Bearer {self.api_key}', }
			return self.headers
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'get_headers( self ) -> Dict[ str, str ]:'
			Logger( ).write( exception )
			raise exception

	def normalize_metadata( self, file_data: Dict[ str, Any ] ) -> Dict[ str, Any ]:
		"""Normalize file metadata.
		
		Purpose:
			Converts a required xAI file response into a stable application-facing metadata
			record.
		
		Args:
			file_data (Dict[str, Any]): Required provider file metadata.
		
		Returns:
			Dict[str, Any]: Application-facing file metadata.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			throw_if( 'file_data', file_data )
			file_id = file_data.get( 'id', '' )
			file_name = file_data.get( 'filename', file_data.get( 'name', '' ) )
			return { 'id': file_id, 'name': file_name, 'filename': file_name,
				'object': file_data.get( 'object', 'file', ),
				'purpose': file_data.get( 'purpose', '', ),
				'bytes': file_data.get( 'bytes', file_data.get( 'size_bytes', 0, ), ),
				'created_at': file_data.get( 'created_at', None, ),
				'expires_at': file_data.get( 'expires_at', None, ),
				'content_type': file_data.get( 'content_type', '', ),
				'public_url': file_data.get( 'public_url', '', ),
				'public_url_expires_at': file_data.get( 'public_url_expires_at', None, ),
				'metadata': file_data, }
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'normalize_metadata( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception

	def upload( self, file_path: str, file_name: str='', purpose: str='assistants',
		expires_after: int=0 ) -> Dict[ str, Any ]:
		"""Upload a file.
		
		Purpose:
			Uploads a required local file to xAI storage with an optional filename,
			compatibility purpose, and expiration duration.
		
		Args:
			file_path (str): Required local file path, up to 512 MB.
			file_name (str): Optional uploaded filename. Defaults to ''.
			purpose (str): Compatibility purpose value stored with the file. Defaults to 'assistants'.
			expires_after (int): Expiration in seconds from 3600 to 2592000. Zero keeps the file indefinitely. Defaults to 0.
		
		Returns:
			Dict[str, Any]: Uploaded file metadata.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			throw_if( 'file_path', file_path )
			if not isinstance( file_path, ( str, Path ) ) or not Path( file_path ).is_file( ):
				raise ValueError( 'file_path must identify a local file.' )
			if Path( file_path ).stat( ).st_size > 512 * 1024 * 1024:
				raise ValueError( 'The upload exceeds the 512 MB file limit.' )
			if not isinstance( file_name, str ) or any( c in file_name for c in '\r\n' ):
				raise ValueError( 'file_name must be a single-line string.' )
			if not isinstance( purpose, str ):
				raise TypeError( 'purpose must be text.' )
			if type( expires_after ) is not int or ( expires_after != 0 and not 3600 <= expires_after <= 2592000 ):
				raise ValueError( 'expires_after must be zero or 3600 to 2592000 seconds.' )
			self.file_path = file_path
			self.file_name = file_name or Path( self.file_path ).name
			self.purpose = purpose
			self.expires_after = expires_after
			self.headers = self.get_headers( )
			self.params = { 'purpose': self.purpose, }
			if self.expires_after > 0:
				self.params[ 'expires_after' ] = str( self.expires_after )
			
			with open( self.file_path, 'rb' ) as source:
				self.response = requests.post( url=(f'{self.base_url.rstrip( "/" )}'
				                                    f'/files'), headers=self.headers,
					data=self.params, files={ 'file': (self.file_name, source,), },
					timeout=self.timeout, )
			
			self.response.raise_for_status( )
			self.metadata = self.response.json( )
			self.file_id = self.metadata[ 'id' ]
			return self.normalize_metadata( self.metadata )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'upload( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception

	def list( self, limit: int=100, pagination_token: str='' ) -> List[ Dict[ str, Any ] ]:
		"""List files.
		
		Purpose:
			Lists uploaded xAI files using an optional result limit and pagination token.
		
		Args:
			limit (int): Page size from 1 to 100 requested. Defaults to 100.
			pagination_token (str): Optional pagination token. Defaults to ''.
		
		Returns:
			List[Dict[str, Any]]: Application-facing file metadata records.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			if type( limit ) is not int or not 1 <= limit <= 100:
				raise ValueError( 'limit must be an integer from 1 to 100.' )
			if not isinstance( pagination_token, str ) or any( c.isspace( ) for c in pagination_token ):
				raise ValueError( 'pagination_token must be a string without whitespace.' )
			self.limit = limit
			self.pagination_token = pagination_token
			self.headers = self.get_headers( )
			self.params = { 'limit': self.limit, }
			if self.pagination_token:
				self.params[ 'pagination_token' ] = self.pagination_token
			
			self.response = requests.get( url=(f'{self.base_url.rstrip( "/" )}/files'),
				headers=self.headers, params=self.params, timeout=self.timeout, )
			self.response.raise_for_status( )
			self.payload = self.response.json( )
			self.file_data = self.payload.get( 'data', [ ], )
			self.next_token = self.payload.get( 'pagination_token' ) or ''
			self.results = [ self.normalize_metadata( item ) for item in self.file_data ]
			self.file_ids = [ item.get( 'id', '', ) for item in self.results if item.get( 'id', '', ) ]
			return self.results
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'list( self, **args ) -> List[ Dict[ str, Any ] ]:'
			Logger( ).write( exception )
			raise exception

	def list_files( self, limit: int=100, pagination_token: str='' ) -> List[ Dict[ str, Any ] ]:
		"""List files.
		
		Purpose:
			Provides the application-compatible alias for xAI file listing.
		
		Args:
			limit (int): Page size from 1 to 100 requested. Defaults to 100.
			pagination_token (str): Optional pagination token. Defaults to ''.
		
		Returns:
			List[Dict[str, Any]]: Application-facing file metadata records.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			self.limit = limit
			self.pagination_token = pagination_token
			return self.list( self.limit, self.pagination_token )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'list_files( self, **args ) -> List[ Dict[ str, Any ] ]:'
			Logger( ).write( exception )
			raise exception

	def retrieve( self, file_id: str ) -> Dict[ str, Any ]:
		"""Retrieve file metadata.
		
		Purpose:
			Retrieves metadata for a required xAI file identifier.
		
		Args:
			file_id (str): Required xAI file identifier.
		
		Returns:
			Dict[str, Any]: Application-facing file metadata.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			throw_if( 'file_id', file_id )
			if not isinstance( file_id, str ) or file_id in ( '.', '..' ) or any( c.isspace( ) or c in '/\\?#%' for c in file_id ):
				raise ValueError( 'file_id must be a single file identifier.' )
			self.file_id = file_id
			self.headers = self.get_headers( )
			self.response = requests.get( url=(f'{self.base_url.rstrip( "/" )}/files/{self.file_id}'),
				headers=self.headers, timeout=self.timeout, )
			self.response.raise_for_status( )
			self.metadata = self.response.json( )
			return self.normalize_metadata( self.metadata )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'retrieve( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception

	def extract( self, file_id: str ) -> bytes:
		"""Download file content.
		
		Purpose:
			Downloads the original content of a required xAI file.
		
		Args:
			file_id (str): Required xAI file identifier.
		
		Returns:
			bytes: Downloaded file content.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			throw_if( 'file_id', file_id )
			if not isinstance( file_id, str ) or file_id in ( '.', '..' ) or any( c.isspace( ) or c in '/\\?#%' for c in file_id ):
				raise ValueError( 'file_id must be a single file identifier.' )
			self.file_id = file_id
			self.headers = self.get_headers( )
			self.response = requests.get( url=(f'{self.base_url.rstrip( "/" )}/files/{self.file_id}/content'),
				headers=self.headers, timeout=self.timeout, )
			self.response.raise_for_status( )
			self.file_content = self.response.content
			return self.file_content
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'extract( self, **args ) -> bytes:'
			Logger( ).write( exception )
			raise exception

	def download( self, file_id: str ) -> bytes:
		"""Download file content.
		
		Purpose:
			Provides the application-compatible alias for xAI file-content download.
		
		Args:
			file_id (str): Required xAI file identifier.
		
		Returns:
			bytes: Downloaded file content.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			return self.extract( file_id )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'download( self, **args ) -> bytes:'
			Logger( ).write( exception )
			raise exception

	def content( self, file_id: str ) -> bytes:
		"""Get file content.
		
		Purpose:
			Provides the application-compatible alias for xAI file-content retrieval.
		
		Args:
			file_id (str): Required xAI file identifier.
		
		Returns:
			bytes: Downloaded file content.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			return self.extract( file_id )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'content( self, **args ) -> bytes:'
			Logger( ).write( exception )
			raise exception

	def delete( self, file_id: str ) -> Dict[ str, Any ]:
		"""Delete a file.
		
		Purpose:
			Deletes a required file from xAI storage.
		
		Args:
			file_id (str): Required xAI file identifier.
		
		Returns:
			Dict[str, Any]: File-deletion result.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			throw_if( 'file_id', file_id )
			if not isinstance( file_id, str ) or file_id in ( '.', '..' ) or any( c.isspace( ) or c in '/\\?#%' for c in file_id ):
				raise ValueError( 'file_id must be a single file identifier.' )
			self.file_id = file_id
			self.headers = self.get_headers( )
			self.response = requests.delete( url=(f'{self.base_url.rstrip( "/" )}/files/{self.file_id}'),
				headers=self.headers, timeout=self.timeout, )
			self.response.raise_for_status( )
			if self.response.content:
				self.metadata = self.response.json( )
			else:
				self.metadata = { 'id': self.file_id, 'deleted': True, 'object': 'file.deleted', }
			
			return { 'id': self.metadata.get( 'id', self.file_id, ),
				'deleted': self.metadata.get( 'deleted', False, ),
				'object': self.metadata.get( 'object', 'file.deleted', ),
				'metadata': self.metadata, }
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'delete( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception

	def get_output_text( self ) -> str:
		"""Get output text.
		
		Purpose:
			Extracts generated text from the latest xAI file-analysis response.
		
		Returns:
			str: Generated response text or an empty string.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			self.output_text = ''
			if self.response is None or isinstance( self.response, requests.Response ):
				return self.output_text
			
			self.response_content = self.response.content
			if self.response_content:
				self.output_text = self.response_content
			
			return self.output_text
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'get_output_text( self ) -> str:'
			Logger( ).write( exception )
			raise exception

	def summarize( self, file_id: str, prompt: str, model: str, instruct: str='',
		temperature: Optional[ float ]=None, top_p: Optional[ float ]=None,
		frequency: float=0.0, presence: float=0.0, max_tokens: Optional[ int ]=0,
		store: bool=False, stream: bool=False, include: Optional[ List[ str ] ]=None,
		previous_id: str='', stream_handler: Any=None ) -> str:
		"""Analyze a file.
		
		Purpose:
			Generates a response to a required prompt using a required xAI file attachment and
			Grok model.
		
		Args:
			file_id (str): Required xAI file identifier.
			prompt (str): Required file-analysis prompt.
			model (str): Required Grok model identifier.
			instruct (str): Optional system instruction. Defaults to ''.
			temperature (Optional[float]): Sampling temperature from 0 to 2, or None for the model default. Defaults to None.
			top_p (Optional[float]): Nucleus probability in (0, 1]. Zero or None omits top_p. Defaults to None.
			frequency (float): Compatibility parameter. Only zero is supported. Defaults to 0.0.
			presence (float): Compatibility parameter. Only zero is supported. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative token limit. Zero or None uses the provider default. Defaults to 0.
			store (bool): Indicates whether xAI stores chat messages. Defaults to False.
			stream (bool): Indicates whether response streaming is enabled. Defaults to False.
			include (Optional[List[str]]): Optional streaming response inclusions. Defaults to None.
			previous_id (str): Previous stored response identifier. Defaults to ''.
			stream_handler (Any): Optional callable receiving each streaming text delta. Defaults to None.
		
		Returns:
			str: Generated file-analysis response.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			throw_if( 'file_id', file_id )
			if not isinstance( file_id, str ) or file_id in ( '.', '..' ) or any( c.isspace( ) or c in '/\\?#%' for c in file_id ):
				raise ValueError( 'file_id must be a single file identifier.' )
			throw_if( 'prompt', prompt )
			if not isinstance( prompt, str ) or not isinstance( instruct, str ):
				raise TypeError( 'prompt and instruct must be text.' )
			if not isinstance( stream, bool ):
				raise TypeError( 'stream must be a boolean.' )
			if stream_handler is not None and not callable( stream_handler ):
				raise TypeError( 'stream_handler must be callable.' )
			self.file_id = file_id
			self.prompt = prompt
			self.model = model
			self.instructions = instruct
			self.temperature = temperature
			self.top_percent = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_output_tokens = max_tokens
			self.store_messages = store
			self.stream = stream
			self.include = include if include is not None else [ ]
			self.previous_id = previous_id
			self.previous_response_id = previous_id
			self.stream_handler = stream_handler
			self.response = None
			self.output_text = ''
			self.parts = [ ]
			self.chunk_content = ''
			self.response_content = ''
			provider = Chat( )
			provider.timeout = self.timeout
			self.chat = provider.build_chat( model=self.model, temperature=self.temperature,
				top_p=self.top_percent, frequency=self.frequency_penalty, presence=self.presence_penalty,
				max_tokens=self.max_output_tokens, store=self.store_messages, include=self.include,
				previous_id=self.previous_response_id )
			self.client = provider.client
			self.chat_values = provider.chat_values
			if self.instructions:
				self.chat.append( system( self.instructions ) )
			
			self.chat.append( user( self.prompt, file( file_id=self.file_id, ), ) )
			
			if self.stream:
				for response, chunk in self.chat.stream( ):
					self.response = response
					self.chunk_content = chunk.content
					if not self.chunk_content:
						continue
					self.parts.append( self.chunk_content )
					
					if self.stream_handler is not None:
						self.stream_handler( self.chunk_content )
				
				self.output_text = ''.join( self.parts )
			else:
				self.response = self.chat.sample( )

			if self.response is None:
				raise RuntimeError( 'xAI returned no file chat response.' )
			self.previous_id = ( self.response.id or '' ) if self.store_messages else ''
			self.previous_response_id = self.previous_id
			return self.output_text or self.get_output_text( )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'summarize( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def search( self, file_id: str, query: str, model: str, instruct: str='',
		temperature: Optional[ float ]=None, top_p: Optional[ float ]=None,
		frequency: float=0.0, presence: float=0.0, max_tokens: Optional[ int ]=0,
		store: bool=False, stream: bool=False, include: Optional[ List[ str ] ]=None,
		previous_id: str='', stream_handler: Any=None ) -> str:
		"""Search a file.
		
		Purpose:
			Answers a required question using a required xAI file attachment.
		
		Args:
			file_id (str): Required xAI file identifier.
			query (str): Required question about the file.
			model (str): Required Grok model identifier.
			instruct (str): Optional system instruction. Defaults to ''.
			temperature (Optional[float]): Sampling temperature from 0 to 2, or None for the model default. Defaults to None.
			top_p (Optional[float]): Nucleus probability in (0, 1]. Zero or None omits top_p. Defaults to None.
			frequency (float): Compatibility parameter. Only zero is supported. Defaults to 0.0.
			presence (float): Compatibility parameter. Only zero is supported. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative token limit. Zero or None uses the provider default. Defaults to 0.
			store (bool): Indicates whether xAI stores chat messages. Defaults to False.
			stream (bool): Indicates whether response streaming is enabled. Defaults to False.
			include (Optional[List[str]]): Optional streaming response inclusions. Defaults to None.
			previous_id (str): Previous stored response identifier. Defaults to ''.
			stream_handler (Any): Optional callable receiving each streaming text delta. Defaults to None.
		
		Returns:
			str: Generated answer based on the attached file.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			throw_if( 'query', query )
			if not isinstance( query, str ):
				raise TypeError( 'query must be text.' )
			self.query_text = query
			self.prompt = ('Answer the following question using the attached file. '
			               'Base the answer on the file content and identify any '
			               'information the file does not provide.\n\n'
			               f'Question: {self.query_text}')
			
			return self.summarize( file_id=file_id, prompt=self.prompt, model=model, instruct=instruct,
				temperature=temperature, top_p=top_p, frequency=frequency, presence=presence,
				max_tokens=max_tokens, store=store, stream=stream, include=include,
				previous_id=previous_id, stream_handler=stream_handler )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'search( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def survey( self, file_id: str, max_chars: int=4000 ) -> Dict[ str, Any ]:
		"""Survey a file.
		
		Purpose:
			Retrieves file metadata and content and returns a bounded textual preview for
			application inspection.
		
		Args:
			file_id (str): Required xAI file identifier.
			max_chars (int): Nonnegative preview length. Zero returns the full text. Defaults to 4000.
		
		Returns:
			Dict[str, Any]: File metadata, preview text, and file identifier.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			if type( max_chars ) is not int or max_chars < 0:
				raise ValueError( 'max_chars must be a nonnegative integer.' )
			self.file_id = file_id
			self.max_chars = max_chars
			self.metadata = self.retrieve( self.file_id )
			self.file_content = self.extract( self.file_id )
			suffix = Path( self.metadata.get( 'filename', '' ) ).suffix.lower( )
			if suffix == '.pdf':
				with pymupdf.open( stream=self.file_content, filetype='pdf' ) as document:
					self.content_text = '\n'.join( page.get_text( ) for page in document )
			elif suffix == '.docx':
				with zipfile.ZipFile( io.BytesIO( self.file_content ) ) as archive:
					root = ET.fromstring( archive.read( 'word/document.xml' ) )
					self.content_text = '\n'.join( node.text or '' for node in
					root.iter( '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t' ) )
			elif suffix in ('.txt', '.md', '.csv', '.json', '.xml', '.html', '.tsv', '.py',
				'.log'):
				self.content_text = self.file_content.decode( 'utf-8-sig', errors='replace' )
			else:
				self.content_text = 'Text preview unavailable for this file type.'
			
			if self.max_chars > 0:
				self.preview = self.content_text[ :self.max_chars ]
			else:
				self.preview = self.content_text
			
			return { 'metadata': self.metadata, 'preview': self.preview, 'file_id': self.file_id, }
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Files'
			exception.method = 'survey( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception

	def __dir__( self ) -> List[ str ]:
		"""Return member names.
		
		Purpose:
			Returns public members exposed by the Grok Files wrapper.
		
		Returns:
			List[str]: Public member names.
		"""
		return [ 'api_key', 'base_url', 'timeout', 'client', 'chat', 'file_path', 'file_name',
			'file_id', 'file_ids', 'purpose', 'expires_after', 'model', 'prompt', 'instructions',
			'temperature', 'top_percent', 'frequency_penalty', 'presence_penalty',
			'max_output_tokens', 'store_messages', 'stream', 'include', 'previous_id',
			'previous_response_id', 'response', 'file_content', 'output_text', 'limit',
			'stream_handler', 'payload', 'query_text', 'response_content', 'params', 'parts', 'metadata',
			'content_text', 'max_chars', 'chunk_content', 'chat_values', 'preview', 'download_format',
			'results', 'headers', 'file_data', 'pagination_token', 'next_token', 'documents', 'model_options', 'purpose_options',
			'format_options', 'tool_options', 'include_options', 'get_headers',
			'normalize_metadata', 'upload', 'list', 'list_files', 'retrieve', 'extract',
			'download', 'content', 'delete', 'get_output_text', 'summarize', 'search', 'survey', ]

class TTS( Grok ):
	"""Provide xAI text-to-speech workflow support.
	
	Purpose:
		Provides batch speech synthesis through the xAI Text-to-Speech REST API. The class
		assigns accepted arguments to object members, constructs the provider-native output
		format and request payload, executes the synthesis request, extracts the returned audio,
		and optionally writes the audio bytes to a local file.
	
	Attributes:
		api_key (str): xAI API key.
		base_url (str): xAI REST API base URL.
		text (str): Text converted to speech, up to 60000 characters.
		language (str): BCP-47 language code used for synthesis.
		voice_id (str): Built-in or custom xAI voice identifier.
		output_format (str | Dict[str, Any]): Requested audio-output configuration.
		codec (str): Requested audio codec.
		speed (float): Speech-speed multiplier from 0.7 to 1.5.
		optimize_streaming_latency (int): Latency-optimization level of 0, 1 or 2.
		text_normalization (bool): Indicates whether written text is normalized before synthesis.
		sample_rate (int): Requested audio sample rate.
		bit_rate (int): Requested MP3 bit rate.
		with_timestamps (bool): Indicates whether character timing metadata is requested.
		audio_path (str): Optional local output path.
		response (Any): Latest HTTP response.
		audio (bytes): Generated audio bytes.
		audio_timestamps (Any): Character timing metadata returned by the provider.
		duration (float): Generated audio duration in seconds.
		content_type (str): MIME type of the generated audio.
		params (Dict[str, Any]): Provider request payload.
		encoded_audio (str): Base64 speech returned in a JSON response.
		filepath (str): Local audio file path.
		output_format_payload (Dict[str, Any]): Codec and rate settings sent for synthesis.
		result (Dict[str, Any]): Parsed speech response including timing information.
		timeout (float): Request deadline in seconds.
	"""
	encoded_audio: Optional[ str ]
	filepath: Optional[ str ]
	output_format_payload: Optional[ Dict[ str, Any ] ]
	result: Optional[ Dict[ str, Any ] ]
	api_key: Optional[ str ]
	base_url: Optional[ str ]
	text: Optional[ str ]
	language: Optional[ str ]
	voice_id: Optional[ str ]
	output_format: Optional[ Union[ str, Dict[ str, Any ] ] ]
	codec: Optional[ str ]
	speed: Optional[ float ]
	optimize_streaming_latency: Optional[ int ]
	text_normalization: Optional[ bool ]
	sample_rate: Optional[ int ]
	bit_rate: Optional[ int ]
	with_timestamps: Optional[ bool ]
	audio_path: Optional[ str ]
	response: Optional[ Any ]
	audio: Optional[ bytes ]
	audio_timestamps: Optional[ Any ]
	duration: Optional[ float ]
	content_type: Optional[ str ]
	params: Optional[ Dict[ str, Any ] ]
	
	def __init__( self ) -> None:
		"""Initialize instance.
		
		Purpose:
			Initializes xAI text-to-speech configuration and runtime state without executing a
			provider request.
		
		Returns:
			None: This method initializes object state.
		"""
		super( ).__init__( )
		self.timeout = 3600
		self.text = ''
		self.language = 'en'
		self.voice_id = 'eve'
		self.output_format = 'mp3'
		self.codec = 'mp3'
		self.speed = 1.0
		self.optimize_streaming_latency = 0
		self.text_normalization = False
		self.sample_rate = 24000
		self.bit_rate = 128000
		self.with_timestamps = False
		self.audio_path = ''
		self.filepath = ''
		self.response = None
		self.audio = b''
		self.audio_timestamps = None
		self.duration = 0.0
		self.content_type = ''
		self.params = { }
		self.output_format_payload = { }
		self.encoded_audio = ''
		self.result = { }

	@property
	def voice_options( self ) -> List[ str ]:
		"""Get voice options.
		
		Purpose:
			Returns the standard built-in xAI voices exposed by the wrapper. Custom voice
			identifiers may also be supplied directly to create_speech().
		
		Returns:
			List[str]: Standard built-in xAI voice identifiers.
		"""
		return [ 'eve', 'ara', 'rex', 'sal', 'leo', 'carina', 'zagan', 'helix', 'orion',
			'luna', 'iris', 'altair', 'zenith', 'perseus', 'helios', 'lux', 'kepler', 'rigel',
			'cosmo', 'celeste', 'ursa', 'sirius', 'lumen', 'castor', 'naksh', 'atlas', 'aurora', 'liora' ]

	@property
	def format_options( self ) -> List[ str ]:
		"""Get audio-format options.
		
		Purpose:
			Returns audio codecs supported by the xAI Text-to-Speech API.
		
		Returns:
			List[str]: Supported audio-codec values.
		"""
		return [ 'mp3', 'wav', 'pcm', 'mulaw', 'alaw', ]

	@property
	def language_options( self ) -> List[ str ]:
		"""Get language options.
		
		Purpose:
			Returns documented language codes exposed by the xAI Text-to-Speech API.
		
		Returns:
			List[str]: Supported language-code values.
		"""
		return [ 'auto', 'en', 'ar-EG', 'ar-SA', 'ar-AE', 'bn', 'zh', 'fr', 'de', 'hi', 'id', 'it',
			'ja', 'ko', 'pt-BR', 'pt-PT', 'ru', 'es-MX', 'es-ES', 'tr', 'vi', ]

	@property
	def sample_rate_options( self ) -> List[ int ]:
		"""Get sample-rate options.
		
		Purpose:
			Returns documented audio sample rates supported by xAI speech synthesis.
		
		Returns:
			List[int]: Supported sample rates in hertz.
		"""
		return [ 8000, 16000, 22050, 24000, 44100, 48000, ]

	@property
	def bit_rate_options( self ) -> List[ int ]:
		"""Get bit-rate options.
		
		Purpose:
			Returns documented MP3 bit rates supported by xAI speech synthesis.
		
		Returns:
			List[int]: Supported MP3 bit rates in bits per second.
		"""
		return [ 32000, 64000, 96000, 128000, 192000, ]

	def build_output_format( self, output_format: str | Dict[ str, Any ]='mp3',
		sample_rate: Optional[ int ]=None, bit_rate: Optional[ int ]=None ) -> Dict[ str, Any ]:
		"""Build output-format configuration.
		
		Purpose:
			Builds the provider-native audio-output configuration from the selected codec,
			sample rate, and MP3 bit rate.
		
		Args:
			output_format (str | Dict[str, Any]): Audio codec or complete provider output
				configuration. Dictionary rates take precedence over separate rates. Defaults to 'mp3'.
			sample_rate (Optional[int]): Supported sample rate in Hz. None selects 24000 Hz.
			bit_rate (Optional[int]): MP3 bit rate in bits per second. None selects 128000 for MP3.
		
		Returns:
			Dict[str, Any]: Provider-ready output-format configuration.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			if not isinstance( output_format, ( str, dict ) ):
				raise TypeError( 'output_format must be a codec or a dictionary.' )
			self.output_format = output_format
			self.sample_rate = sample_rate
			self.bit_rate = bit_rate
			if isinstance( self.output_format, dict ):
				self.output_format_payload = self.output_format.copy( )
				self.codec = self.output_format_payload.get( 'codec', 'mp3' )
				self.sample_rate = self.output_format_payload.get( 'sample_rate', self.sample_rate )
				self.bit_rate = self.output_format_payload.get( 'bit_rate', self.bit_rate )
			else:
				self.codec = self.output_format
				self.output_format_payload = { 'codec': self.codec, }
			if self.codec not in self.format_options:
				raise ValueError( 'Unsupported speech codec.' )
			if self.sample_rate is not None and ( type( self.sample_rate ) is not int or self.sample_rate not in self.sample_rate_options ):
				raise ValueError( 'Unsupported audio sample rate.' )
			if self.codec == 'mp3' and self.bit_rate is not None:
				if type( self.bit_rate ) is not int or self.bit_rate not in self.bit_rate_options:
					raise ValueError( 'Unsupported MP3 bit rate.' )
			if self.sample_rate is None:
				self.sample_rate = 24000
				
			if self.bit_rate is None:
				self.bit_rate = 128000

			self.output_format_payload[ 'codec' ] = self.codec
			self.output_format_payload[ 'sample_rate' ] = self.sample_rate
			if self.codec == 'mp3':
				self.output_format_payload[ 'bit_rate' ] = self.bit_rate
			else:
				self.output_format_payload.pop( 'bit_rate', None, )
			
			return self.output_format_payload
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'TTS'
			exception.method = 'build_output_format( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception

	def extract_audio( self ) -> bytes:
		"""Extract generated audio.
		
		Purpose:
			Extracts audio bytes and available response metadata from the latest xAI
			Text-to-Speech response. Both direct binary responses and JSON responses containing
			base64-encoded audio are supported.
		
		Returns:
			bytes: Generated audio bytes.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			throw_if( 'response', self.response )
			self.encoded_audio = ''
			self.audio = b''
			self.result = { }
			self.audio_timestamps = None
			self.duration = 0.0
			self.content_type = self.response.headers.get( 'Content-Type', '' )
			if 'application/json' in self.content_type.lower( ):
				self.result = self.response.json( )
				self.encoded_audio = self.result.get( 'audio', '', )
				if self.encoded_audio:
					self.audio = base64.b64decode( self.encoded_audio, validate=True )
				
				self.audio_timestamps = self.result.get( 'audio_timestamps', None, )
				self.duration = self.result.get( 'duration', 0.0 ) or 0.0
				self.content_type = self.result.get( 'content_type', self.content_type ) or self.content_type
			else:
				self.audio = self.response.content
			
			throw_if( 'audio', self.audio )
			return self.audio
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'TTS'
			exception.method = 'extract_audio( self ) -> bytes:'
			Logger( ).write( exception )
			raise exception

	def create_speech( self, text: str, language: str='en', voice_id: str='eve',
		output_format: str | Dict[ str, Any ]='mp3', speed: float=1.0,
		optimize_streaming_latency: int=0, text_normalization: bool=False,
		sample_rate: Optional[ int ]=None, bit_rate: Optional[ int ]=None,
		filepath: str='', audio_path: str='', with_timestamps: bool=False ) -> bytes:
		"""Create speech.
		
		Purpose:
			Converts required text into speech through the xAI batch Text-to-Speech endpoint
			using the selected language, built-in or custom voice, output codec, sample rate,
			MP3 bit rate, speed, normalization, latency, and timestamp controls.
		
		Args:
			text (str): Required speech input of at most 60000 characters.
			language (str): BCP-47 language code or auto. Defaults to 'en'.
			voice_id (str): Built-in or custom xAI voice identifier. Defaults to 'eve'.
			output_format (str | Dict[str, Any]): Audio codec or complete provider output
				configuration. Dictionary rates take precedence over separate rates. Defaults to 'mp3'.
			speed (float): Speech-speed multiplier from 0.7 to 1.5. Defaults to 1.0.
			optimize_streaming_latency (int): Latency-optimization level of 0, 1 or 2. Defaults to 0.
			text_normalization (bool): Indicates whether written text is normalized before
				synthesis. Defaults to False.
			sample_rate (Optional[int]): Supported sample rate in Hz. None selects 24000 Hz.
			bit_rate (Optional[int]): MP3 bit rate in bits per second. None selects 128000 for MP3.
			filepath (str): Optional local output path. Defaults to ''.
			audio_path (str): Fallback destination when filepath is empty. Defaults to ''.
			with_timestamps (bool): Indicates whether character timing metadata is requested. Defaults to False.
		
		Returns:
			bytes: Generated audio bytes.
		
		Raises:
			Error: Raised after logging an invalid argument or operation failure.
		"""
		try:
			throw_if( 'text', text )
			throw_if( 'language', language )
			throw_if( 'voice_id', voice_id )
			if not isinstance( text, str ) or len( text ) > 60000:
				raise ValueError( 'text must contain at most 60000 characters.' )
			if not isinstance( language, str ) or language.casefold( ) not in ( code.casefold( ) for code in self.language_options ):
				raise ValueError( 'Select a supported speech language or auto.' )
			if not isinstance( voice_id, str ) or any( c.isspace( ) for c in voice_id ):
				raise ValueError( 'Expected a built-in or custom voice identifier.' )
			if type( speed ) not in ( int, float ) or not 0.7 <= speed <= 1.5:
				raise ValueError( 'speed must be between 0.7 and 1.5.' )
			if type( optimize_streaming_latency ) is not int or optimize_streaming_latency not in ( 0, 1, 2 ):
				raise ValueError( 'optimize_streaming_latency must be 0, 1 or 2.' )
			if not isinstance( text_normalization, bool ) or not isinstance( with_timestamps, bool ):
				raise TypeError( 'text_normalization and with_timestamps must be booleans.' )
			if not isinstance( filepath, ( str, Path ) ) or not isinstance( audio_path, ( str, Path ) ):
				raise TypeError( 'Expected a local speech output path.' )
			self.response = None
			self.audio = b''
			self.result = { }
			self.audio_timestamps = None
			self.duration = 0.0
			self.content_type = ''
			self.text = text
			self.language = language
			self.voice_id = voice_id
			self.output_format = output_format
			self.speed = speed
			self.optimize_streaming_latency = optimize_streaming_latency
			self.text_normalization = text_normalization
			self.sample_rate = sample_rate
			self.bit_rate = bit_rate
			self.filepath = filepath or audio_path
			self.audio_path = self.filepath
			self.with_timestamps = with_timestamps
			self.build_output_format( self.output_format, self.sample_rate, self.bit_rate )
			self.params = { 'text': self.text, 'language': self.language, 'voice_id': self.voice_id,
				'output_format': self.output_format_payload, 'speed': self.speed,
				'optimize_streaming_latency': self.optimize_streaming_latency,
				'text_normalization': self.text_normalization,
				'with_timestamps': self.with_timestamps, }
			self.response = requests.post( url=(f'{self.base_url.rstrip( "/" )}/tts'),
				headers={ 'Authorization': f'Bearer {self.api_key}',
					'Content-Type': 'application/json', }, json=self.params,
				timeout=self.timeout, )
			self.response.raise_for_status( )
			self.audio = self.extract_audio( )
			if self.audio_path:
				with open( self.audio_path, 'wb' ) as target:
					target.write( self.audio )
			
			return self.audio
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'TTS'
			exception.method = 'create_speech( self, **args ) -> bytes:'
			Logger( ).write( exception )
			raise exception

	def __dir__( self ) -> List[ str ]:
		"""Return member names.
		
		Purpose:
			Returns public members exposed by the Grok text-to-speech wrapper.
		
		Returns:
			List[str]: Public member names.
		"""
		return [ 'api_key', 'base_url', 'timeout', 'text', 'language', 'voice_id', 'output_format',
			'codec', 'speed', 'optimize_streaming_latency', 'text_normalization', 'sample_rate',
			'bit_rate', 'with_timestamps', 'audio_path', 'filepath', 'response', 'audio',
			'output_format_payload', 'encoded_audio', 'result', 'audio_timestamps', 'duration',
			'content_type', 'params', 'voice_options',
			'format_options', 'language_options', 'sample_rate_options', 'bit_rate_options',
			'build_output_format', 'extract_audio', 'create_speech', ]

class Translation( Grok ):
	"""Provide xAI audio-translation workflow support.
	
	Purpose:
		Provides spoken-audio translation by transcribing a required audio file through the
		xAI Speech-to-Text API and translating the resulting transcript through a required
		Grok text model. The class assigns accepted arguments to object members before
		constructing either provider request.
	
	Attributes:
		api_key (str): xAI API key.
		base_url (str): xAI REST API base URL.
		audio_path (str): Local audio-file path used by the current request.
		file_name (str): Source audio filename.
		mime_type (str): Source audio MIME type.
		source_language (str): Optional language code used for transcript formatting.
		target_language (str): Required translation target language.
		text_format (bool): Enables text formatting with an explicit supported source language.
		keyterm (str): Optional transcription-bias term.
		model (str): Grok text model used for translation.
		prompt (str): Translation prompt sent to the Grok model.
		response (Any): Latest provider response.
		transcript (str): Text returned by the Speech-to-Text API.
		translation (str): Text returned by the Grok translation request.
		result (Dict[str, Any]): Parsed Speech-to-Text response.
		params (List[Tuple[str, str]]): Speech-to-Text multipart parameters.
		chat (Any): xAI chat used for translation.
		client (Optional[Client]): xAI SDK client.
		duration (float): Source audio duration returned by Speech-to-Text.
		words (List[Dict[str, Any]]): Word-level transcription segments.
		instructions (str): System instructions for translation.
		response_content (str): Text received from the native chat response.
		suffix (str): Lowercase file extension used for MIME lookup.
		timeout (float): Request deadline in seconds.
		transcriber (Transcription): Speech recognizer for the source recording.
		transcription_response (Any): Original recognition response retained during translation.
	"""
	instructions: Optional[ str ]
	response_content: Optional[ str ]
	suffix: Optional[ str ]
	transcription_response: Optional[ Any ]
	api_key: Optional[ str ]
	base_url: Optional[ str ]
	audio_path: Optional[ str ]
	file_name: Optional[ str ]
	mime_type: Optional[ str ]
	source_language: Optional[ str ]
	target_language: Optional[ str ]
	keyterm: Optional[ str ]
	model: Optional[ str ]
	prompt: Optional[ str ]
	response: Optional[ Any ]
	text_format: Optional[ bool ]
	transcriber: Optional[ 'Transcription' ]
	transcript: Optional[ str ]
	translation: Optional[ str ]
	result: Optional[ Dict[ str, Any ] ]
	params: Optional[ List[ tuple[ str, str ] ] ]
	chat: Optional[ Any ]
	client: Optional[ Client ]
	duration: Optional[ float ]
	words: Optional[ List[ Dict[ str, Any ] ] ]
	
	def __init__( self, model: str='grok-4.3' ) -> None:
		"""Initialize instance.
		
		Purpose:
			Initializes xAI audio-translation configuration and runtime state without
			executing a provider request.
		
		Args:
			model (str): Default Grok text model used for translation. Defaults to 'grok-4.3'.
		
		Returns:
			None: This method initializes object state.
		"""
		super( ).__init__( )
		self.timeout = 3600
		self.audio_path = ''
		self.file_name = ''
		self.mime_type = ''
		self.source_language = ''
		self.target_language = 'en'
		self.text_format = False
		self.keyterm = ''
		self.model = model
		self.prompt = ''
		self.instructions = ''
		self.response = None
		self.transcription_response = None
		self.transcriber = Transcription( )
		self.suffix = ''
		self.transcript = ''
		self.translation = ''
		self.result = { }
		self.params = [ ]
		self.chat = None
		self.client = None
		self.duration = 0.0
		self.words = [ ]
		self.response_content = ''

	@property
	def model_options( self ) -> List[ str ]:
		"""Get translation-model options.
		
		Purpose:
			Returns Grok text models exposed for transcript translation.
		
		Returns:
			List[str]: Supported Grok text model identifiers.
		"""
		return [ model for model in cfg.GROK_TEXT_MODELS if model != 'grok-build-0.1' ]

	@property
	def language_options( self ) -> List[ str ]:
		"""Get language options.
		
		Purpose:
			Returns language codes supported for xAI Speech-to-Text formatting and transcript
			translation selection.
		
		Returns:
			List[str]: Supported language-code values.
		"""
		return self.transcriber.language_options[ 1: ]

	@property
	def mime_options( self ) -> List[ str ]:
		"""Get audio MIME-type options.
		
		Purpose:
			Returns common container MIME types accepted by the xAI Speech-to-Text endpoint.
		
		Returns:
			List[str]: Supported audio MIME-type values.
		"""
		return self.transcriber.mime_options

	@property
	def format_options( self ) -> List[ bool ]:
		"""Get text-formatting options.
		
		Purpose:
			Returns the Boolean values supported by the Speech-to-Text inverse text
			normalization argument.
		
		Returns:
			List[bool]: Available text-formatting values.
		"""
		return [ False, True, ]

	def get_mime_type( self, path: str ) -> str:
		"""Get audio MIME type.
		
		Purpose:
			Determines the MIME type of a required local audio file from its extension.
		
		Args:
			path (str): Required local audio container file, up to 500 MB.
		
		Returns:
			str: Audio MIME type.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			self.mime_type = self.transcriber.get_mime_type( path )
			self.audio_path = self.transcriber.audio_path
			self.suffix = self.transcriber.suffix
			return self.mime_type
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Translation'
			exception.method = 'get_mime_type( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def transcribe( self, path: str, source_language: str='', text_format: bool=False,
		mime_type: str='', keyterm: str='' ) -> str:
		"""Transcribe source audio.
		
		Purpose:
			Transcribes a required local audio file through the xAI Speech-to-Text endpoint
			using optional language-formatting and keyterm controls.
		
		Args:
			path (str): Required local audio container file, up to 500 MB.
			source_language (str): Optional language code used with text formatting. Defaults to ''.
			text_format (bool): Enables text formatting with an explicit supported source language. Defaults to False.
			mime_type (str): Optional source-audio MIME type. Defaults to ''.
			keyterm (str): Optional transcription term of at most 50 characters. Defaults to ''.
		
		Returns:
			str: Generated source transcript.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			self.translation = ''
			self.response_content = ''
			self.response = None
			self.transcription_response = None
			self.transcript = ''
			self.result = { }
			self.words = [ ]
			self.duration = 0.0
			self.transcriber.timeout = self.timeout
			self.audio_path = path
			self.source_language = source_language
			self.text_format = text_format
			self.mime_type = mime_type
			self.keyterm = keyterm
			self.transcript = self.transcriber.transcribe( self.audio_path, self.source_language,
				self.text_format, self.mime_type, self.keyterm )
			self.source_language = self.transcriber.language
			self.mime_type = self.transcriber.mime_type
			self.suffix = self.transcriber.suffix
			self.file_name = self.transcriber.file_name
			self.transcription_response = self.transcriber.response
			self.response = self.transcription_response
			self.result = self.transcriber.result
			self.duration = self.transcriber.duration
			self.words = self.transcriber.words
			self.params = self.transcriber.params
			return self.transcript
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Translation'
			exception.method = 'transcribe( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def get_output_text( self ) -> str:
		"""Get translated text.
		
		Purpose:
			Extracts translated text from the latest Grok chat response.
		
		Returns:
			str: Generated translated text or an empty string.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			self.translation = ''
			if self.response is None or self.response is self.transcription_response:
				return self.translation
			
			self.response_content = self.response.content
			if self.response_content:
				self.translation = self.response_content
			
			return self.translation
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Translation'
			exception.method = 'get_output_text( self ) -> str:'
			Logger( ).write( exception )
			raise exception

	def translate( self, path: str, target_language: str, model: str, source_language: str='',
		text_format: bool=False, mime_type: str='', keyterm: str='', instruct: str='' ) -> str:
		"""Translate spoken audio.
		
		Purpose:
			Transcribes a required local audio file through xAI Speech-to-Text and translates
			the transcript into a required target language through a required Grok text model.
		
		Args:
			path (str): Required local audio container file, up to 500 MB.
			target_language (str): Required target language or language code.
			model (str): Required Grok text model identifier.
			source_language (str): Optional source-language formatting code. Defaults to ''.
			text_format (bool): Enables text formatting with an explicit supported source language. Defaults to False.
			mime_type (str): Optional source-audio MIME type. Defaults to ''.
			keyterm (str): Optional transcription term of at most 50 characters. Defaults to ''.
			instruct (str): Optional translation system instruction. Defaults to ''.
		
		Returns:
			str: Generated translated text.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			throw_if( 'target_language', target_language )
			throw_if( 'model', model )
			if not isinstance( target_language, str ) or not isinstance( instruct, str ):
				raise TypeError( 'target_language and instruct must be text.' )
			if model not in self.model_options:
				raise ValueError( 'Select a configured Grok text model for translation.' )
			self.target_language = target_language
			self.model = model
			self.instructions = instruct
			self.transcript = self.transcribe( path, source_language, text_format, mime_type, keyterm )
			self.prompt = (f'Translate the following transcript into '
			               f'{self.target_language}. Preserve the meaning, '
			               f'tone, names, numbers, technical terms, and '
			               f'speaker distinctions. Return only the translated '
			               f'text.\n\n{self.transcript}')
			self.client = Client( api_key=self.api_key, timeout=self.timeout, )
			self.chat = self.client.chat.create( model=self.model, )
			if self.instructions:
				self.chat.append( system( self.instructions ) )
			
			self.chat.append( user( self.prompt ) )
			self.response = self.chat.sample( )
			self.translation = self.get_output_text( )
			throw_if( 'translation', self.translation )
			return self.translation
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Translation'
			exception.method = 'translate( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def __dir__( self ) -> List[ str ]:
		"""Return member names.
		
		Purpose:
			Returns public members exposed by the Grok Translation wrapper.
		
		Returns:
			List[str]: Public member names.
		"""
		return [ 'api_key', 'base_url', 'timeout', 'audio_path', 'file_name', 'mime_type',
			'source_language', 'target_language', 'text_format', 'keyterm', 'model', 'prompt',
			'instructions', 'response', 'transcript', 'translation', 'result', 'params', 'chat',
			'transcriber', 'transcription_response', 'suffix', 'response_content',
			'client', 'duration', 'words', 'model_options', 'language_options', 'mime_options',
			'format_options', 'get_mime_type', 'transcribe', 'get_output_text', 'translate', ]

class Transcription( Grok ):
	"""Provide xAI speech-to-text workflow support.
	
	Purpose:
		Provides batch audio transcription through the xAI Speech-to-Text REST API. The class
		assigns accepted arguments to object members, constructs the provider multipart request,
		uploads the required local audio file, and extracts transcript text, duration, detected
		language, word-level timestamps, and channel-level results from the provider response.
	
	Attributes:
		api_key (str): xAI API key.
		base_url (str): xAI REST API base URL.
		audio_path (str): Local audio-file path used by the current request.
		file_name (str): Source audio filename.
		mime_type (str): Source audio MIME type.
		language (str): Source language code, required for text formatting.
		text_format (bool): Enables text formatting with an explicit supported source language.
		model (str): Transcription model identifier.
		multichannel (bool): Transcribe channels independently.
		keyterm (Union[str, List[str]]): Optional transcription-bias term.
		response (Any): Latest provider response.
		transcript (str): Transcript extracted from the latest response.
		result (Dict[str, Any]): Parsed Speech-to-Text response.
		words (List[Dict[str, Any]]): Word-level transcription results.
		channels (List[Dict[str, Any]]): Channel-level transcription results.
		duration (float): Audio duration returned by the provider.
		params (List[Tuple[str, str]]): Multipart Speech-to-Text parameters.
		content_type (str): Response media type used to select the decoder.
		filepath (str): Local audio file path.
		output_format (bool): Whether to format recognized text.
		suffix (str): Lowercase file extension used for MIME lookup.
		timeout (float): Request deadline in seconds.
		media_types (Dict[str, str]): Container extensions mapped to multipart media types.
	"""
	media_types: Dict[ str, str ] = {
		'.mp3': 'audio/mpeg', '.mpeg': 'audio/mpeg', '.mpga': 'audio/mpeg', '.wav': 'audio/wav',
		'.flac': 'audio/flac', '.ogg': 'audio/ogg', '.oga': 'audio/ogg', '.opus': 'audio/opus',
		'.webm': 'audio/webm', '.m4a': 'audio/mp4', '.mp4': 'audio/mp4', '.aac': 'audio/aac',
		'.mkv': 'video/x-matroska', '.avi': 'video/x-msvideo', '.mov': 'video/quicktime', }
	model: Optional[ str ]
	content_type: Optional[ str ]
	filepath: Optional[ str ]
	output_format: Optional[ bool ]
	suffix: Optional[ str ]
	api_key: Optional[ str ]
	base_url: Optional[ str ]
	audio_path: Optional[ str ]
	file_name: Optional[ str ]
	mime_type: Optional[ str ]
	language: Optional[ str ]
	text_format: Optional[ bool ]
	keyterm: Optional[ Union[ str, List[ str ] ] ]
	multichannel: Optional[ bool ]
	response: Optional[ Any ]
	transcript: Optional[ str ]
	result: Optional[ Dict[ str, Any ] ]
	words: Optional[ List[ Dict[ str, Any ] ] ]
	channels: Optional[ List[ Dict[ str, Any ] ] ]
	duration: Optional[ float ]
	params: Optional[ List[ tuple[ str, str ] ] ]
	
	def __init__( self ) -> None:
		"""Initialize instance.
		
		Purpose:
			Initializes xAI Speech-to-Text configuration and runtime state without executing a
			provider request.
		
		Returns:
			None: This method initializes object state.
		"""
		super( ).__init__( )
		self.timeout = 3600
		self.audio_path = ''
		self.filepath = ''
		self.file_name = ''
		self.mime_type = ''
		self.language = ''
		self.text_format = False
		self.output_format = False
		self.keyterm = ''
		self.model = 'grok-voice-transcribe-2.0'
		self.multichannel = False
		self.response = None
		self.transcript = ''
		self.result = { }
		self.words = [ ]
		self.channels = [ ]
		self.duration = 0.0
		self.params = [ ]
		self.content_type = ''
		self.suffix = ''

	@property
	def format_options( self ) -> List[ bool ]:
		"""Get text-formatting options.
		
		Purpose:
			Returns the Boolean values accepted by the xAI inverse text-normalization argument.
		
		Returns:
			List[bool]: Available text-formatting values.
		"""
		return [ False, True, ]

	@property
	def language_options( self ) -> List[ str ]:
		"""Get language options.
		
		Purpose:
			Returns language codes supported by the xAI Speech-to-Text workflow.
		
		Returns:
			List[str]: Supported language-code values.
		"""
		return [ '', 'ar', 'bs', 'bg', 'yue', 'ca', 'zh', 'hr', 'cs', 'da', 'nl', 'en', 'fil',
			'fi', 'fr', 'de', 'el', 'hi', 'hu', 'id', 'it', 'ja', 'ko', 'mk', 'ms', 'nb', 'fa',
			'pl', 'pt', 'ro', 'ru', 'sk', 'es', 'sv', 'th', 'tr', 'uk', 'ur', 'vi',
			'es-MX', 'es-ES', 'pt-BR', 'pt-PT', 'ar-EG', 'ar-AE', 'ar-SA' ]

	@property
	def mime_options( self ) -> List[ str ]:
		"""Get audio MIME-type options.
		
		Purpose:
			Returns common audio MIME types accepted by the xAI Speech-to-Text endpoint.
		
		Returns:
			List[str]: Supported audio MIME-type values.
		"""
		return list( dict.fromkeys( self.media_types.values( ) ) ) + [
			'audio/mp3', 'audio/x-wav', 'audio/m4a', 'audio/x-m4a', 'video/mp4', 'video/webm' ]

	def get_mime_type( self, path: str ) -> str:
		"""Get audio MIME type.
		
		Purpose:
			Determines the MIME type of a required local audio file from its extension.
		
		Args:
			path (str): Required local audio container file, up to 500 MB.
		
		Returns:
			str: Audio MIME type.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			throw_if( 'path', path )
			if not isinstance( path, ( str, Path ) ):
				raise TypeError( 'path must be a local audio path.' )
			self.audio_path = path
			self.suffix = Path( self.audio_path ).suffix.lower( )
			self.mime_type = self.media_types.get( self.suffix, '' )
			throw_if( 'mime_type', self.mime_type )
			return self.mime_type
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Transcription'
			exception.method = 'get_mime_type( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def transcribe( self, path: str, language: str='', format: bool=False, mime_type: str='',
		keyterm: Union[ str, List[ str ] ]='', model: str='grok-voice-transcribe-2.0',
		multichannel: bool=False ) -> str:
		"""Transcribe audio.
		
		Purpose:
			Uploads a required local audio file to the xAI batch Speech-to-Text endpoint and
			returns the generated transcript. Optional language, inverse text normalization,
			MIME type, and keyterm-bias settings are included when supplied.
		
		Args:
			path (str): Required local audio container file, up to 500 MB.
			language (str): Source language code, required for text formatting. Defaults to ''.
			format (bool): Enables text formatting with an explicit supported source language. Defaults to False.
			mime_type (str): Optional source-audio MIME type. Defaults to ''.
			keyterm (Union[str, List[str]]): Up to 100 terms of 1–50 characters each. Defaults to ''.
			model (str): Batch transcription model identifier. Defaults to 'grok-voice-transcribe-2.0'.
			multichannel (bool): Request separate channel transcripts. Defaults to False.

		Returns:
			str: Transcript text, falling back to channel texts in response order.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			throw_if( 'path', path )
			if not isinstance( path, ( str, Path ) ) or not Path( path ).is_file( ):
				raise ValueError( 'Expected a local audio file.' )
			if not 0 < Path( path ).stat( ).st_size <= 500 * 1024 * 1024:
				raise ValueError( 'Audio must be nonempty and at most 500 MB.' )
			if model != 'grok-voice-transcribe-2.0':
				raise ValueError( 'Expected the grok-voice-transcribe-2.0 batch model.' )
			if not isinstance( format, bool ) or not isinstance( multichannel, bool ):
				raise TypeError( 'format and multichannel must be booleans.' )
			if language not in self.language_options:
				raise ValueError( 'Unsupported transcription language.' )
			if format:
				throw_if( 'language', language )
				if language.split( '-' )[ 0 ] not in ( 'ar', 'zh', 'en', 'fr', 'de', 'ja', 'pt', 'ru', 'es', 'sv', 'vi' ):
					raise ValueError( 'Text formatting is unavailable for this source language.' )
			if not isinstance( keyterm, ( str, list ) ):
				raise TypeError( 'keyterm must be text or a list of terms.' )
			if keyterm:
				terms = [ keyterm ] if isinstance( keyterm, str ) else keyterm
				if len( terms ) > 100:
					raise ValueError( 'At most 100 key terms are supported.' )
				for term in terms:
					throw_if( 'keyterm', term )
					if not isinstance( term, str ) or len( term ) > 50:
						raise ValueError( 'Each key term must be text of at most 50 characters.' )
			if mime_type != '' and mime_type not in self.mime_options:
				raise ValueError( 'Unsupported source media type.' )
			self.transcript = ''
			self.result = { }
			self.words = [ ]
			self.channels = [ ]
			self.duration = 0.0
			self.response = None
			self.audio_path = path
			self.filepath = path
			self.language = language
			self.text_format = format
			self.output_format = format
			self.mime_type = mime_type
			self.keyterm = keyterm
			self.model = model
			self.multichannel = multichannel
			self.file_name = Path( self.audio_path ).name
			self.suffix = Path( self.file_name ).suffix.lower( )
			if not self.mime_type:
				self.mime_type = self.media_types.get( self.suffix, '' )
				throw_if( 'mime_type', self.mime_type )
			self.params = [ ( 'model', self.model ), ( 'format', str( self.text_format ).lower( ) ),
				( 'multichannel', str( self.multichannel ).lower( ) ) ]

			if self.language:
				self.params.append( ('language', self.language,) )
			
			if self.keyterm:
				self.params.extend( ('keyterm', item) for item in
				([ self.keyterm ] if isinstance( self.keyterm, str ) else self.keyterm) )
			
			with open( self.audio_path, 'rb' ) as source:
				self.response = requests.post( url=(f'{self.base_url.rstrip( "/" )}'
				                                    f'/stt'),
					headers={ 'Authorization': (f'Bearer {self.api_key}'), }, data=self.params,
					files={ 'file': (self.file_name, source, self.mime_type,), },
					timeout=self.timeout, )
			
			self.response.raise_for_status( )
			self.content_type = self.response.headers.get( 'Content-Type', '' )
			if 'application/json' in self.content_type.lower( ):
				self.result = self.response.json( )
				self.transcript = self.result.get( 'text', '' ) or ''
				self.language = self.result.get( 'language', self.language ) or self.language
				self.duration = self.result.get( 'duration', 0.0 ) or 0.0
				self.words = self.result.get( 'words', [ ], ) or [ ]
				self.channels = self.result.get( 'channels', [ ], ) or [ ]
			else:
				self.transcript = self.response.text
				self.result = { 'text': self.transcript, 'language': self.language,
					'duration': self.duration, 'words': self.words, 'channels': self.channels, }
			
			if self.multichannel and not self.transcript and self.channels:
				self.transcript = '\n'.join( channel[ 'text' ] for channel in self.channels if channel.get( 'text' ) )
			throw_if( 'transcript', self.transcript )
			return self.transcript
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Transcription'
			exception.method = 'transcribe( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def get_result( self ) -> Dict[ str, Any ]:
		"""Get transcription result.
		
		Purpose:
			Returns the complete parsed response from the latest xAI Speech-to-Text request.
		
		Returns:
			Dict[str, Any]: Parsed transcription response.
		"""
		return self.result

	def get_words( self ) -> List[ Dict[ str, Any ] ]:
		"""Get word-level results.
		
		Purpose:
			Returns word-level transcription timestamps from the latest xAI response.
		
		Returns:
			List[Dict[str, Any]]: Word-level transcription results.
		"""
		return self.words

	def get_channels( self ) -> List[ Dict[ str, Any ] ]:
		"""Get channel-level results.
		
		Purpose:
			Returns channel-level transcription results from the latest xAI response.
		
		Returns:
			List[Dict[str, Any]]: Channel-level transcription results.
		"""
		return self.channels

	def __dir__( self ) -> List[ str ]:
		"""Return member names.
		
		Purpose:
			Returns public members exposed by the Grok Transcription wrapper.
		
		Returns:
			List[str]: Public member names.
		"""
		return [ 'api_key', 'base_url', 'timeout', 'audio_path', 'filepath', 'file_name',
			'mime_type', 'language', 'text_format', 'output_format', 'keyterm', 'response',
			'model', 'suffix', 'multichannel', 'media_types',
			'transcript', 'result', 'words', 'channels', 'duration', 'params', 'content_type',
			'format_options', 'language_options', 'mime_options', 'get_mime_type', 'transcribe',
			'get_result', 'get_words', 'get_channels', ]

class Collections( Grok ):
	"""Provide xAI Collections workflow support.
	
	Purpose:
		Provides xAI collection creation, listing, retrieval, updating, deletion, document
		management, and semantic search. The class uses the xAI Management API key for
		collection and indexed-document administration and the standard xAI API key for
		semantic collection searches.
	
	Attributes:
		client (Optional[Client]): xAI SDK client used for collection searches.
		api_key (str): Standard xAI API key.
		management_key (str): xAI Management API key.
		base_url (str): Standard xAI REST API base URL.
		management_base_url (str): xAI Management API base URL.
		model (str): Grok model retained by search workflows.
		prompt (str): Semantic-search query.
		name (str): Collection name used by the current operation.
		description (str): Collection description used by the current operation.
		file_path (str): Local document path used by an upload operation.
		file_name (str): Document filename used by the current operation.
		file_id (str): xAI file identifier used by the current operation.
		file_ids (List[str]): File identifiers used by a batch operation.
		store_id (str): Application-facing collection identifier.
		store_ids (List[str]): Application-facing collection identifiers.
		collection_id (str): Provider collection identifier.
		collection_ids (List[str]): Provider collection identifiers.
		request (Dict[str, Any]): Latest request data.
		response (Any): Latest provider response.
		result (Any): Normalized result from the latest operation.
		params (Dict[str, Any]): Query-string parameters.
		payload (Dict[str, Any]): JSON request body.
		headers (Dict[str, str]): HTTP request headers.
		team_id (str): Optional xAI team identifier.
		limit (int): Page size from 1 to 100.
		order (str): Result ordering.
		sort_by (str): Result sort field.
		pagination_token (str): Pagination token.
		next_token (str): Pagination token returned by the provider.
		filter (str): Provider filter expression.
		collections (Dict[str, str]): Configured collection labels and identifiers.
		documents (Dict[str, str]): Configured document labels and identifiers.
		chat (Any): Native chat session for the active request.
		collection_data (List[Dict[str, Any]]): Unmodified collection records on the current page.
		content (str): Text retained for the collection workflow.
		fields (Dict[str, Any]): Document metadata submitted for indexing.
		method (str): HTTP verb for the management request.
		number (int): Default number of requested outputs.
		output_text (str): Generated answer grounded in collection documents.
		resource_path (str): Resource path relative to the management endpoint.
		response_format (str): Requested output representation.
		results (List[Dict[str, Any]]): Normalized records from the latest page.
		timeout (float): Request deadline in seconds.
		tool_settings (Dict[str, Any]): Arguments for the collection search tool.
	"""
	collection_data: Optional[ List[ Dict[ str, Any ] ] ]
	content: Optional[ str ]
	fields: Optional[ Dict[ str, Any ] ]
	method: Optional[ str ]
	number: Optional[ int ]
	resource_path: Optional[ str ]
	response_format: Optional[ str ]
	results: Optional[ List[ Dict[ str, Any ] ] ]
	client: Optional[ Client ]
	api_key: Optional[ str ]
	management_key: Optional[ str ]
	base_url: Optional[ str ]
	management_base_url: Optional[ str ]
	model: Optional[ str ]
	prompt: Optional[ str ]
	name: Optional[ str ]
	description: Optional[ str ]
	file_path: Optional[ str ]
	file_name: Optional[ str ]
	file_id: Optional[ str ]
	file_ids: Optional[ List[ str ] ]
	store_id: Optional[ str ]
	store_ids: Optional[ List[ str ] ]
	collection_id: Optional[ str ]
	collection_ids: Optional[ List[ str ] ]
	request: Optional[ Dict[ str, Any ] ]
	tool_settings: Optional[ Dict[ str, Any ] ]
	chat: Optional[ Any ]
	output_text: Optional[ str ]
	response: Optional[ Any ]
	result: Optional[ Any ]
	params: Optional[ Dict[ str, Any ] ]
	payload: Optional[ Dict[ str, Any ] ]
	headers: Optional[ Dict[ str, str ] ]
	team_id: Optional[ str ]
	limit: Optional[ int ]
	order: Optional[ str ]
	sort_by: Optional[ str ]
	pagination_token: Optional[ str ]
	next_token: Optional[ str ]
	filter: Optional[ str ]
	collections: Optional[ Dict[ str, str ] ]
	documents: Optional[ Dict[ str, str ] ]
	
	def __init__( self, model: str='grok-4.3' ) -> None:
		"""Initialize instance.
		
		Purpose:
			Initializes xAI collection-management and semantic-search state without executing a
			provider request.
		
		Args:
			model (str): Default Grok model retained by collection-search workflows. Defaults to 'grok-4.3'.
		
		Returns:
			None: This method initializes object state.
		"""
		super( ).__init__( )
		self.management_key = cfg.XAI_MANAGEMENT_KEY
		self.management_base_url = cfg.XAI_MANAGEMENT_BASE_URL
		self.timeout = 3600
		self.client = None
		self.model = model
		self.prompt = ''
		self.response_format = ''
		self.number = 1
		self.content = ''
		self.name = ''
		self.description = ''
		self.file_path = ''
		self.file_name = ''
		self.file_id = ''
		self.file_ids = [ ]
		self.store_id = ''
		self.store_ids = [ ]
		self.collection_id = ''
		self.collection_ids = [ ]
		self.request = { }
		self.tool_settings = { }
		self.chat = None
		self.output_text = ''
		self.response = None
		self.result = None
		self.params = { }
		self.payload = { }
		self.headers = { }
		self.team_id = ''
		self.limit = 100
		self.order = 'desc'
		self.sort_by = 'collection_name'
		self.pagination_token = ''
		self.next_token = ''
		self.filter = ''
		self.collection_data = [ ]
		self.results = [ ]
		self.fields = { }
		self.method = ''
		self.resource_path = ''
		self.collections = cfg.GROK_COLLECTIONS.copy( )
		self.documents = cfg.GROK_DOCUMENTS.copy( )

	@property
	def model_options( self ) -> List[ str ]:
		"""Get model options.
		
		Purpose:
			Returns Grok models exposed for collection-grounded generation workflows.
		
		Returns:
			List[str]: Supported Grok model identifiers.
		"""
		return [ model for model in cfg.GROK_TEXT_MODELS if model != 'grok-build-0.1' ]

	@property
	def order_options( self ) -> List[ str ]:
		"""Get ordering options.
		
		Purpose:
			Returns ordering values supported by xAI collection and document list operations.
		
		Returns:
			List[str]: Supported ordering values.
		"""
		return [ 'asc', 'desc', ]

	@property
	def collection_sort_options( self ) -> List[ str ]:
		"""Get collection sort options.
		
		Purpose:
			Returns fields supported for sorting collection-list results.
		
		Returns:
			List[str]: Supported collection sort fields.
		"""
		return [ 'collection_name', 'created_at', 'documents_count' ]

	@property
	def document_sort_options( self ) -> List[ str ]:
		"""Get document sort options.
		
		Purpose:
			Returns fields supported for sorting collection-document results.
		
		Returns:
			List[str]: Supported document sort fields.
		"""
		return [ 'name', 'created_at', 'size_bytes', 'status' ]

	def get_collection_id( self, store_id: str ) -> str:
		"""Get provider collection identifier.
		
		Purpose:
			Resolves a required application-facing store identifier or configured collection
			label to the corresponding xAI collection identifier.
		
		Args:
			store_id (str): Required store identifier or configured collection label.
		
		Returns:
			str: Provider collection identifier.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			throw_if( 'store_id', store_id )
			if not isinstance( store_id, str ):
				raise TypeError( 'store_id must be a collection label or identifier.' )
			self.store_id = store_id
			self.collection_id = self.collections.get( self.store_id, self.store_id )
			if self.collection_id in ( '.', '..' ) or any( c.isspace( ) or c in '/\\?#%' for c in self.collection_id ):
				raise ValueError( 'Expected a configured label or a single collection identifier.' )
			return self.collection_id
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'get_collection_id( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def get_collection_name( self, collection_id: str ) -> str:
		"""Get configured collection name.
		
		Purpose:
			Resolves a required provider collection identifier to its configured
			application-facing label when one is available.
		
		Args:
			collection_id (str): Required provider collection identifier.
		
		Returns:
			str: Configured collection label or the original identifier.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			throw_if( 'collection_id', collection_id )
			if not isinstance( collection_id, str ):
				raise TypeError( 'collection_id must be a string.' )
			self.collection_id = collection_id
			for label, identifier in self.collections.items( ):
				if identifier == self.collection_id:
					return label
			
			return self.collection_id
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'get_collection_name( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def build_management_headers( self ) -> Dict[ str, str ]:
		"""Build Management API headers.
		
		Purpose:
			Builds authenticated JSON headers for xAI collection-management requests.
		
		Returns:
			Dict[str, str]: Management API request headers.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			self.headers = { 'Authorization': (f'Bearer {self.management_key}'),
				'Content-Type': 'application/json', }
			return self.headers
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'build_management_headers( self ) -> Dict[ str, str ]:'
			Logger( ).write( exception )
			raise exception

	def execute_management_request( self, method: str, path: str,
		params: Optional[ Dict[ str, Any ] ]=None,
		payload: Optional[ Dict[ str, Any ] ]=None ) -> Any:
		"""Execute Management API request.
		
		Purpose:
			Executes an authenticated xAI collection-management request and returns its decoded
			JSON body when present.
		
		Args:
			method (str): GET, POST, PUT, PATCH or DELETE.
			path (str): Required Management API resource path.
			params (Optional[Dict[str, Any]]): Optional query-string parameters. Defaults to None.
			payload (Optional[Dict[str, Any]]): Optional JSON request body. Defaults to None.
		
		Returns:
			Any: Decoded JSON response or an empty dictionary.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			throw_if( 'method', method )
			throw_if( 'path', path )
			if method not in ( 'GET', 'POST', 'PUT', 'PATCH', 'DELETE' ):
				raise ValueError( 'Unsupported collection management method.' )
			if not isinstance( path, str ) or ( path != '/collections' and not path.startswith( '/collections/' ) ):
				raise ValueError( 'Expected a collection management path.' )
			if any( part in ( '', '.', '..' ) for part in path[ 1: ].split( '/' ) ) or any( c in path for c in '\\?#%' ):
				raise ValueError( 'Invalid collection management path.' )
			if params is not None and not isinstance( params, dict ):
				raise TypeError( 'params must be a dictionary.' )
			if payload is not None and not isinstance( payload, dict ):
				raise TypeError( 'payload must be a dictionary.' )
			self.method = method
			self.resource_path = path
			self.params = params if params is not None else { }
			self.payload = payload if payload is not None else { }
			team_id = self.params.get( 'team_id', '' )
			if not isinstance( team_id, str ) or any( c.isspace( ) for c in team_id ):
				raise ValueError( 'team_id must be a string without whitespace.' )
			self.headers = self.build_management_headers( )
			self.response = requests.request( method=self.method,
				url=(f'{self.management_base_url.rstrip( "/" )}/'
				     f'{self.resource_path.lstrip( "/" )}'), headers=self.headers,
				params=self.params if self.params else None,
				json=self.payload if self.payload else None, timeout=self.timeout, )
			self.response.raise_for_status( )
			
			if not self.response.content:
				self.result = { }
				return self.result
			
			self.result = self.response.json( )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'execute_management_request( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception

	def normalize_collection( self, collection: Dict[ str, Any ] ) -> Dict[ str, Any ]:
		"""Normalize collection metadata.
		
		Purpose:
			Converts required xAI collection metadata into a stable application-facing record.
		
		Args:
			collection (Dict[str, Any]): Required provider collection metadata.
		
		Returns:
			Dict[str, Any]: Application-facing collection metadata.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			throw_if( 'collection', collection )
			if not isinstance( collection, dict ):
				raise TypeError( 'Expected a collection record.' )
			collection_id = collection.get( 'collection_id', collection.get( 'id', '' ) )
			throw_if( 'collection_id', collection_id )
			name = collection.get( 'collection_name', collection.get( 'name', '' ) )
			return { 'id': collection_id, 'collection_id': collection_id,
				'name': name, 'collection_name': name,
				'description': collection.get( 'collection_description',
					collection.get( 'description', '', ), ),
				'created_at': collection.get( 'created_at', None, ),
				'documents_count': collection.get( 'documents_count', 0, ),
				'collection_type': collection.get( 'collection_type', '', ),
				'index_configuration': collection.get( 'index_configuration', { }, ),
				'chunk_configuration': collection.get( 'chunk_configuration', { }, ),
				'field_definitions': collection.get( 'field_definitions', [ ], ),
				'metadata': collection, }
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'normalize_collection( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception

	def normalize_collection_list( self, payload: Dict[ str, Any ] ) -> List[ Dict[ str, Any ] ]:
		"""Normalize collection list.
		
		Purpose:
			Converts a required xAI collection-list response into application-facing records
			and updates the configured name-to-identifier mapping.
		
		Args:
			payload (Dict[str, Any]): Required provider collection-list response.
		
		Returns:
			List[Dict[str, Any]]: Application-facing collection metadata records.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			throw_if( 'payload', payload )
			if not isinstance( payload, dict ) or not isinstance( payload.get( 'collections' ), list ):
				raise ValueError( 'Expected a collection list response.' )
			self.payload = payload
			self.next_token = self.payload.get( 'pagination_token' ) or ''
			self.collection_data = self.payload.get( 'collections', [ ], ) or [ ]
			self.results = [ self.normalize_collection( item ) for item in self.collection_data ]
			for item in self.results:
				if item[ 'name' ] and item[ 'id' ]:
					label = item[ 'name' ]
					if label in self.collections and self.collections[ label ] != item[ 'id' ]:
						label = f'{label} ({item["id"]})'
					self.collections[ label ] = item[ 'id' ]
			
			return self.results
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'normalize_collection_list( self, **args ) -> List[ Dict[ str, Any ] ]:'
			Logger( ).write( exception )
			raise exception

	def get_text_output( self, response: Any ) -> Any:
		"""Get collection-search output.
		
		Purpose:
			Extracts the text of a collection-grounded chat response. Direct retrieval returns
			the SDK search response through retrieve_matches.
		
		Args:
			response (Any): Required xAI collection-search response.
		
		Returns:
			str: Generated answer from the native chat response.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			throw_if( 'response', response )
			self.response = response
			self.output_text = self.response.content
			return self.output_text
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'get_text_output( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception

	def create( self, name: str, description: str='' ) -> Dict[ str, Any ]:
		"""Create a collection.
		
		Purpose:
			Creates an xAI collection with a required name and optional description.
		
		Args:
			name (str): Required collection name.
			description (str): Optional collection description. Defaults to ''.
		
		Returns:
			Dict[str, Any]: Created collection metadata.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			throw_if( 'name', name )
			if not isinstance( name, str ) or not isinstance( description, str ):
				raise TypeError( 'Collection name and description must be text.' )
			self.name = name
			self.description = description
			self.payload = { 'collection_name': self.name, }
			if self.description:
				self.payload[ 'collection_description' ] = self.description
			
			self.result = self.execute_management_request( 'POST', '/collections',
				payload=self.payload, )
			self.result = self.normalize_collection( self.result )
			self.collection_id = self.result[ 'id' ]
			if self.name and self.collection_id:
				self.collections[ self.name ] = self.collection_id
			
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'create( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception

	def list( self, limit: int=100, order: str='desc', sort_by: str='collection_name',
		pagination_token: str='', filter: str='', team_id: str='' ) -> List[ Dict[ str, Any ] ]:
		"""List collections.
		
		Purpose:
			Lists xAI collections using pagination, ordering, sorting, filtering, and optional
			team scope.
		
		Args:
			limit (int): Maximum number of collections requested. Defaults to 100.
			order (str): Result ordering. Defaults to 'desc'.
			sort_by (str): Field from collection_sort_options. Defaults to 'collection_name'.
			pagination_token (str): Optional pagination token. Defaults to ''.
			filter (str): Optional collection metadata filter. Defaults to ''.
			team_id (str): Optional team identifier. Defaults to ''.
		
		Returns:
			List[Dict[str, Any]]: Application-facing collection metadata records.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			if type( limit ) is not int or not 1 <= limit <= 100:
				raise ValueError( 'limit must be an integer from 1 to 100.' )
			if order not in self.order_options or sort_by not in self.collection_sort_options:
				raise ValueError( 'Unsupported sort field or order.' )
			if not isinstance( pagination_token, str ) or any( c.isspace( ) for c in pagination_token ):
				raise ValueError( 'pagination_token must be a string without whitespace.' )
			if not isinstance( filter, str ):
				raise TypeError( 'filter must be text.' )
			self.limit = limit
			self.order = order
			self.sort_by = sort_by
			self.pagination_token = pagination_token
			self.filter = filter
			self.team_id = team_id
			self.params = { 'limit': self.limit, 'order': self.order, 'sort_by': self.sort_by, }
			
			if self.pagination_token:
				self.params[ 'pagination_token' ] = self.pagination_token
			
			if self.filter:
				self.params[ 'filter' ] = self.filter
			
			if self.team_id != '':
				self.params[ 'team_id' ] = self.team_id
			
			self.result = self.execute_management_request( 'GET', '/collections',
				params=self.params, )
			return self.normalize_collection_list( self.result )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'list( self, **args ) -> List[ Dict[ str, Any ] ]:'
			Logger( ).write( exception )
			raise exception

	def retrieve( self, store_id: str, team_id: str='' ) -> Dict[ str, Any ]:
		"""Retrieve a collection.
		
		Purpose:
			Retrieves metadata for a required xAI collection.
		
		Args:
			store_id (str): Required collection identifier or configured label.
			team_id (str): Optional team identifier. Defaults to ''.
		
		Returns:
			Dict[str, Any]: Application-facing collection metadata.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			self.get_collection_id( store_id )
			self.team_id = team_id
			self.params = { }
			
			if self.team_id != '':
				self.params[ 'team_id' ] = self.team_id
			
			self.result = self.execute_management_request( 'GET',
				f'/collections/{self.collection_id}', params=self.params, )
			return self.normalize_collection( self.result )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'retrieve( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception

	def update( self, store_id: str, name: str='', description: str='' ) -> Dict[ str, Any ]:
		"""Update a collection.
		
		Purpose:
			Updates the name or description of a required xAI collection.
		
		Args:
			store_id (str): Required collection identifier or configured label.
			name (str): Optional replacement collection name. Defaults to ''.
			description (str): Optional replacement collection description. Defaults to ''.
		
		Returns:
			Dict[str, Any]: Updated collection metadata.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			self.get_collection_id( store_id )
			if not isinstance( name, str ) or not isinstance( description, str ):
				raise TypeError( 'Collection name and description must be text.' )
			if name:
				throw_if( 'name', name )
			self.name = name
			self.description = description
			self.payload = { }
			if self.name:
				self.payload[ 'collection_name' ] = self.name
			
			if self.description:
				self.payload[ 'collection_description' ] = self.description
			
			throw_if( 'payload', self.payload )
			self.result = self.execute_management_request( 'PUT',
				f'/collections/{self.collection_id}', payload=self.payload, )
			self.result = self.normalize_collection( self.result )
			if self.name:
				for label, identifier in list( self.collections.items( ) ):
					if identifier == self.collection_id and label != self.name:
						del self.collections[ label ]
				self.collections[ self.name ] = self.collection_id
			
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'update( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception

	def delete( self, store_id: str, team_id: str='' ) -> bool:
		"""Delete a collection.
		
		Purpose:
			Deletes a required xAI collection.
		
		Args:
			store_id (str): Required collection identifier or configured label.
			team_id (str): Optional team identifier. Defaults to ''.
		
		Returns:
			bool: True when the deletion request completes.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			self.get_collection_id( store_id )
			self.team_id = team_id
			self.params = { }
			if self.team_id != '':
				self.params[ 'team_id' ] = self.team_id
			
			self.execute_management_request( 'DELETE', f'/collections/{self.collection_id}',
				params=self.params, )
			
			for label, identifier in list( self.collections.items( ) ):
				if identifier == self.collection_id:
					del self.collections[ label ]
			
			return True
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'delete( self, **args ) -> bool:'
			Logger( ).write( exception )
			raise exception

	def add_document( self, store_id: str, file_id: str,
		fields: Optional[ Dict[ str, Any ] ]=None ) -> Any:
		"""Add a document to a collection.
		
		Purpose:
			Adds a required existing xAI file to a required collection and optionally assigns
			document metadata fields.
		
		Args:
			store_id (str): Required collection identifier or configured label.
			file_id (str): Required xAI file identifier.
			fields (Optional[Dict[str, Any]]): Optional collection document fields. Defaults to None.
		
		Returns:
			Any: Provider document-addition result.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			self.get_collection_id( store_id )
			throw_if( 'file_id', file_id )
			if not isinstance( file_id, str ) or file_id in ( '.', '..' ) or any( c.isspace( ) or c in '/\\?#%' for c in file_id ):
				raise ValueError( 'Expected a single file identifier.' )
			self.file_id = file_id
			if fields is not None and not isinstance( fields, dict ):
				raise TypeError( 'fields must be a dictionary.' )
			self.fields = fields if fields is not None else { }
			self.payload = { }
			if self.fields:
				self.payload[ 'fields' ] = self.fields
			
			self.result = self.execute_management_request( 'POST',
				(f'/collections/{self.collection_id}/'
				 f'documents/{self.file_id}'), payload=self.payload, )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'add_document( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception

	def list_documents( self, store_id: str, limit: int=100, order: str='desc', sort_by: str='name',
		pagination_token: str='', filter: str='', team_id: str='' ) -> List[ Dict[ str, Any ] ]:
		"""List collection documents.
		
		Purpose:
			Lists documents in a required xAI collection using pagination, ordering, sorting,
			filtering, and optional team scope.
		
		Args:
			store_id (str): Required collection identifier or configured label.
			limit (int): Maximum number of documents requested. Defaults to 100.
			order (str): Result ordering. Defaults to 'desc'.
			sort_by (str): Field from document_sort_options. Defaults to 'name'.
			pagination_token (str): Optional pagination token. Defaults to ''.
			filter (str): Optional document filter expression. Defaults to ''.
			team_id (str): Optional team identifier. Defaults to ''.
		
		Returns:
			List[Dict[str, Any]]: Collection document metadata.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			self.get_collection_id( store_id )
			if type( limit ) is not int or not 1 <= limit <= 100:
				raise ValueError( 'limit must be an integer from 1 to 100.' )
			if order not in self.order_options or sort_by not in self.document_sort_options:
				raise ValueError( 'Unsupported sort field or order.' )
			if not isinstance( pagination_token, str ) or any( c.isspace( ) for c in pagination_token ):
				raise ValueError( 'pagination_token must be a string without whitespace.' )
			if not isinstance( filter, str ):
				raise TypeError( 'filter must be text.' )
			self.limit = limit
			self.order = order
			self.sort_by = sort_by
			self.pagination_token = pagination_token
			self.filter = filter
			self.team_id = team_id
			self.params = { 'limit': self.limit, 'order': self.order, 'sort_by': self.sort_by, }
			
			if self.pagination_token:
				self.params[ 'pagination_token' ] = self.pagination_token
			
			if self.filter:
				self.params[ 'filter' ] = self.filter
			
			if self.team_id != '':
				self.params[ 'team_id' ] = self.team_id
			
			self.result = self.execute_management_request( 'GET',
				(f'/collections/{self.collection_id}/'
				 f'documents'), params=self.params, )
			self.next_token = self.result.get( 'pagination_token' ) or ''
			return self.result.get( 'documents', [ ], ) or [ ]
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'list_documents( self, **args ) -> List[ Dict[ str, Any ] ]:'
			Logger( ).write( exception )
			raise exception

	def retrieve_document( self, store_id: str, file_id: str, team_id: str='' ) -> Dict[ str, Any ]:
		"""Retrieve collection document.
		
		Purpose:
			Retrieves metadata for a required document in a required xAI collection.
		
		Args:
			store_id (str): Required collection identifier or configured label.
			file_id (str): Required xAI file identifier.
			team_id (str): Optional team identifier. Defaults to ''.
		
		Returns:
			Dict[str, Any]: Collection document metadata.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			self.get_collection_id( store_id )
			throw_if( 'file_id', file_id )
			if not isinstance( file_id, str ) or file_id in ( '.', '..' ) or any( c.isspace( ) or c in '/\\?#%' for c in file_id ):
				raise ValueError( 'Expected a single file identifier.' )
			self.file_id = file_id
			self.team_id = team_id
			self.params = { }
			
			if self.team_id != '':
				self.params[ 'team_id' ] = self.team_id
			
			self.result = self.execute_management_request( 'GET',
				(f'/collections/{self.collection_id}/'
				 f'documents/{self.file_id}'), params=self.params, )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'retrieve_document( self, **args ) -> Dict[ str, Any ]:'
			Logger( ).write( exception )
			raise exception

	def regenerate_document( self, store_id: str, file_id: str, team_id: str='' ) -> Any:
		"""Regenerate document index.
		
		Purpose:
			Regenerates semantic indices for a required document in a required xAI collection.
		
		Args:
			store_id (str): Required collection identifier or configured label.
			file_id (str): Required xAI file identifier.
			team_id (str): Optional team identifier. Defaults to ''.
		
		Returns:
			Any: Provider regeneration result.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			self.get_collection_id( store_id )
			throw_if( 'file_id', file_id )
			if not isinstance( file_id, str ) or file_id in ( '.', '..' ) or any( c.isspace( ) or c in '/\\?#%' for c in file_id ):
				raise ValueError( 'Expected a single file identifier.' )
			self.file_id = file_id
			self.team_id = team_id
			self.params = { }
			
			if self.team_id != '':
				self.params[ 'team_id' ] = self.team_id
			
			self.result = self.execute_management_request( 'PATCH',
				(f'/collections/{self.collection_id}/'
				 f'documents/{self.file_id}'), params=self.params, )
			return self.result
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'regenerate_document( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception

	def remove_document( self, store_id: str, file_id: str, team_id: str='' ) -> bool:
		"""Remove a collection document.
		
		Purpose:
			Removes a required document from a required xAI collection without deleting the
			underlying xAI file.
		
		Args:
			store_id (str): Required collection identifier or configured label.
			file_id (str): Required xAI file identifier.
			team_id (str): Optional team identifier. Defaults to ''.
		
		Returns:
			bool: True when the removal request completes.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			self.get_collection_id( store_id )
			throw_if( 'file_id', file_id )
			if not isinstance( file_id, str ) or file_id in ( '.', '..' ) or any( c.isspace( ) or c in '/\\?#%' for c in file_id ):
				raise ValueError( 'Expected a single file identifier.' )
			self.file_id = file_id
			self.team_id = team_id
			self.params = { }
			
			if self.team_id != '':
				self.params[ 'team_id' ] = self.team_id
			
			self.execute_management_request( 'DELETE', (f'/collections/{self.collection_id}/'
			                                            f'documents/{self.file_id}'),
				params=self.params, )
			return True
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'remove_document( self, **args ) -> bool:'
			Logger( ).write( exception )
			raise exception

	def batch_get_documents( self, store_id: str, file_ids: List[ str ],
		team_id: str='' ) -> List[ Dict[ str, Any ] ]:
		"""Retrieve document metadata in a batch.
		
		Purpose:
			Retrieves metadata for required file identifiers in a required xAI collection.
		
		Args:
			store_id (str): Required collection identifier or configured label.
			file_ids (List[str]): Required xAI file identifiers.
			team_id (str): Optional team identifier. Defaults to ''.
		
		Returns:
			List[Dict[str, Any]]: Requested collection document metadata.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			self.get_collection_id( store_id )
			throw_if( 'file_ids', file_ids )
			if not isinstance( file_ids, list ):
				raise TypeError( 'file_ids must be a list.' )
			for identifier in file_ids:
				throw_if( 'file_id', identifier )
				if not isinstance( identifier, str ) or any( c.isspace( ) or c in '/\\?#%' for c in identifier ):
					raise ValueError( 'Expected a list of file identifiers.' )
			self.file_ids = file_ids
			self.team_id = team_id
			self.params = { 'file_ids': self.file_ids, }
			
			if self.team_id != '':
				self.params[ 'team_id' ] = self.team_id
			
			self.result = self.execute_management_request( 'GET',
				(f'/collections/{self.collection_id}/'
				 f'documents:batchGet'), params=self.params, )
			return self.result.get( 'documents', [ ], ) or [ ]
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'batch_get_documents( self, **args ) -> List[ Dict[ str, Any ] ]:'
			Logger( ).write( exception )
			raise exception

	def retrieve_matches( self, prompt: str, store_id: str, filter: str='' ) -> Any:
		"""Retrieve matching collection documents.

		Purpose:
			Executes direct collection retrieval independently of text generation.

		Args:
			prompt (str): Required semantic-search query.
			store_id (str): Required collection identifier or configured label.
			filter (str): Must be empty because the pinned SDK has no metadata filter. Defaults to ''.

		Returns:
			Any: Native collection-search response.

		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			throw_if( 'prompt', prompt )
			self.get_collection_id( store_id )
			if filter != '':
				raise NotImplementedError( 'The xAI SDK does not support filtered collection searches.' )
			if not isinstance( prompt, str ):
				raise TypeError( 'prompt must be text.' )
			self.prompt = prompt
			self.collection_ids = [ self.collection_id ]
			self.filter = filter
			self.client = Client( api_key=self.api_key, management_api_key=self.management_key, timeout=self.timeout )
			self.request = { 'query': self.prompt, 'collection_ids': self.collection_ids }
			self.response = self.client.collections.search( **self.request )
			return self.response
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'retrieve_matches( self, **args ) -> Any:'
			Logger( ).write( exception )
			raise exception

	def search( self, prompt: str, store_id: str, model: str, filter: str='' ) -> str:
		"""Search a collection.
		
		Purpose:
			Generates a grounded answer from the selected xAI collection and model.
		
		Args:
			prompt (str): Required semantic-search query.
			store_id (str): Required collection identifier or configured label.
			model (str): Required Grok model used for generation.
			filter (str): Compatibility argument. Nonempty filters are unsupported for grounded generation. Defaults to ''.
		
		Returns:
			str: Generated grounded response.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			throw_if( 'prompt', prompt )
			self.get_collection_id( store_id )
			throw_if( 'model', model )
			if filter != '':
				raise NotImplementedError( 'The xAI SDK does not support filtered collection searches.' )
			if not isinstance( prompt, str ):
				raise TypeError( 'prompt must be text.' )
			self.prompt = prompt
			if model not in self.model_options:
				raise ValueError( 'Select a configured Grok text model for collection search.' )
			self.model = model
			self.filter = filter
			self.collection_ids = [ self.collection_id, ]
			self.client = Client( api_key=self.api_key, management_api_key=self.management_key, timeout=self.timeout )
			self.tool_settings = { 'collection_ids': self.collection_ids }
			self.chat = self.client.chat.create( model=self.model, tools=[ collections_search( **self.tool_settings ) ] )
			self.chat.append( user( self.prompt ) )
			self.response = self.chat.sample( )
			return self.get_text_output( self.response )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'search( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def survey( self, prompt: str, store_ids: List[ str ], model: str, filter: str='' ) -> str:
		"""Search multiple collections.
		
		Purpose:
			Generates a grounded answer for a required query across multiple required xAI
			collections.
		
		Args:
			prompt (str): Required semantic-search query.
			store_ids (List[str]): Required collection identifiers or configured labels.
			model (str): Required Grok model used for generation.
			filter (str): Compatibility argument. Nonempty filters are unsupported for grounded generation. Defaults to ''.
		
		Returns:
			str: Generated grounded response.
		
		Raises:
			Error: Raised after logging a validation or provider failure.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'store_ids', store_ids )
			throw_if( 'model', model )
			if filter != '':
				raise NotImplementedError( 'The xAI SDK does not support filtered collection searches.' )
			if not isinstance( prompt, str ):
				raise TypeError( 'prompt must be text.' )
			self.prompt = prompt
			self.store_ids = store_ids
			if model not in self.model_options:
				raise ValueError( 'Select a configured Grok text model for collection search.' )
			self.model = model
			self.filter = filter
			if not isinstance( self.store_ids, list ):
				raise TypeError( 'store_ids must be a list of collection identifiers or labels.' )
			self.collection_ids = [ self.get_collection_id( item ) for item in self.store_ids ]
			self.client = Client( api_key=self.api_key, management_api_key=self.management_key, timeout=self.timeout )
			self.tool_settings = { 'collection_ids': self.collection_ids }
			self.chat = self.client.chat.create( model=self.model, tools=[ collections_search( **self.tool_settings ) ] )
			self.chat.append( user( self.prompt ) )
			self.response = self.chat.sample( )
			return self.get_text_output( self.response )
		except Error:
			raise
		except Exception as e:
			exception = Error( e )
			exception.module = 'grok'
			exception.cause = 'Collections'
			exception.method = 'survey( self, **args ) -> str:'
			Logger( ).write( exception )
			raise exception

	def __dir__( self ) -> List[ str ]:
		"""Return member names.
		
		Purpose:
			Returns public members exposed by the Grok Collections wrapper.
		
		Returns:
			List[str]: Public member names.
		"""
		return [ 'api_key', 'management_key', 'base_url', 'management_base_url', 'timeout',
			'client', 'model', 'prompt', 'response_format', 'number', 'content', 'name',
			'description', 'file_path', 'file_name', 'file_id', 'file_ids', 'store_id',
			'store_ids', 'chat', 'collection_data', 'fields', 'method', 'resource_path',
			'results', 'output_text', 'tool_settings',
			'collection_id', 'collection_ids', 'request', 'response', 'result', 'params',
			'payload',
			'headers', 'team_id', 'limit', 'order', 'sort_by', 'pagination_token', 'next_token',
			'filter', 'collections', 'documents', 'model_options', 'order_options',
			'collection_sort_options', 'document_sort_options', 'get_collection_id',
			'get_collection_name', 'build_management_headers', 'execute_management_request',
			'normalize_collection', 'normalize_collection_list', 'get_text_output', 'create',
			'list', 'retrieve', 'update', 'delete', 'add_document', 'list_documents',
			'retrieve_document', 'regenerate_document', 'remove_document', 'batch_get_documents',
			'retrieve_matches', 'search', 'survey', ]
