//+------------------------------------------------------------------+
//|                                                 SyntheticEA.mq5  |
//|                                  Copyright 2026, Quant Lab Corp. |
//+------------------------------------------------------------------+
#property copyright "Copyright 2026, Quant Lab Corp."
#property version   "1.00"
#property strict

// --- System Input Parameter Gate ---
input string   InpSymbolName      = "Volatility 25 (1s) Index";  // Target Instrument
input int      InpSocketPort      = 5555;            // Shared Network Port
input int      InpMaxSpreadPoints = 6500;             // Max Execution Spread
input int      InpMaxOpenTrades   = 3;               // Operational Risk Limit
input double   InpLotSize         = 0.005;           // Standard Volatility Lot Allocation
input ulong    InpMagicNumber     = 20260704;        // System Identification Code
input int      InpSlippagePoints  = 100;              // Allowed Deviation Limit

// --- Global System State Variables ---
int            socketHandle       = INVALID_HANDLE;
datetime       lastConnectionAttempt = 0;

// Forward Declarations of Function Gates
void AttemptSocketHandshake();
void ProcessIncomingPayload(string incomingText);
void ExecuteMarketOrder(ENUM_ORDER_TYPE orderType);
int  CountActiveSystemPositions();

//+------------------------------------------------------------------+
//| Expert initialization function                                   |
//+------------------------------------------------------------------+
int OnInit()
  {
   Print("--- SyntheticEA: Initialization Pipeline Activated ---");
   
   // Pre-flight setup validations
   if(!SymbolSelect(InpSymbolName, true))
     {
      Print("[CRITICAL ERR] Target symbol '", InpSymbolName, "' failed to activate in Market Watch.");
      return(INIT_FAILED);
     }
     
   AttemptSocketHandshake();
   return(INIT_SUCCEEDED);
  }

//+------------------------------------------------------------------+
//| Expert deinitialization function                                 |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   if(socketHandle != INVALID_HANDLE)
     {
      SocketClose(socketHandle);
      Print("[EA SYSTEM] TCP network socket context closed gracefully.");
      socketHandle = INVALID_HANDLE;
     }
  }

//+------------------------------------------------------------------+
//| Expert tick function                                             |
//+------------------------------------------------------------------+
void OnTick()
  {
   // Maintain resilient architecture: Reconnect if socket connection drops out
   if(socketHandle == INVALID_HANDLE)
     {
      datetime now = TimeLocal();
      if(now - lastConnectionAttempt > 10) // Guard throttle to prevent system lag loops
        {
         AttemptSocketHandshake();
        }
      return;
     }

   // Read the streaming network buffer
   uint bytesAvailable = SocketIsReadable(socketHandle);
   if(bytesAvailable > 0)
     {
      uchar buffer[];
      ArrayResize(buffer, bytesAvailable);
      
      int readBytes = SocketRead(socketHandle, buffer, bytesAvailable, 100);
      if(readBytes > 0)
        {
         string payloadText = CharArrayToString(buffer, 0, readBytes, CP_UTF8);
         ProcessIncomingPayload(payloadText);
        }
     }
  }

//+------------------------------------------------------------------+
//| Connects to the local Python socket network server               |
//+------------------------------------------------------------------+
void AttemptSocketHandshake()
  {
   lastConnectionAttempt = TimeLocal();
   socketHandle = SocketCreate();
   
   if(socketHandle == INVALID_HANDLE)
     {
      Print("[CRITICAL ERR] Socket creation failure. Code: ", GetLastError());
      return;
     }
     
   Print("[EA SYSTEM] Attempting handshake link on Port: ", InpSocketPort);
   if(SocketConnect(socketHandle, "127.0.0.1", InpSocketPort, 5000))
     {
      Print("[EA SYSTEM] Success: Handshake pipeline locked into Python Server.");
     }
   else
     {
      Print("[WARNING] Handshake failed. Server offline? Retrying in 10s... Code: ", GetLastError());
      SocketClose(socketHandle);
      socketHandle = INVALID_HANDLE;
     }
  }

//+------------------------------------------------------------------+
//| Handles network string processing safely                         |
//+------------------------------------------------------------------+
void ProcessIncomingPayload(string incomingText)
  {
   // Ensure string terminates with our specific newline marker
   ushort newlineChar = StringGetCharacter(incomingText, StringLen(incomingText)-1);
   if(newlineChar != '\n' && newlineChar != '\r')
     {
      // Partial text package received, wait for next clean block buffer fill
      return; 
     }
     
   // Clean tracking display string
   StringTrimRight(incomingText);
   Print("[STREAM RECEIVED]: ", incomingText);
   
   // --- Native High-Cohesion String Scraper for JSON Input Format ---
   string searchAction = "\"action\": \"";
   int actionPos = StringFind(incomingText, searchAction);
   if(actionPos == -1) return;
   
   int startPos = actionPos + StringLen(searchAction);
   int endPos = StringFind(incomingText, "\"", startPos);
   if(endPos == -1) return;
   
   string tradeAction = StringSubstr(incomingText, startPos, endPos - startPos);
   Print("[EA ORDER GATE] Parsed Directional Target Signal: ", tradeAction);
   
   // --- Global Execution Infrastructure Constraints ---
   if(tradeAction == "HOLD" || tradeAction == "UNKNOWN_REGIME")
     {
      return; // Maintain baseline posture, skip execution evaluations
     }
     
   // Constraint Rule 1: Max Open Account Trades Risk Cap Limit Check
   if(CountActiveSystemPositions() >= InpMaxOpenTrades)
     {
      Print("[EXECUTION BLOCKED] System exposure maximum open limit reached (", InpMaxOpenTrades, ").");
      return;
     }
     
   // Constraint Rule 2: Spread Safety Tolerance Verification Gate Check
   double ask = SymbolInfoDouble(InpSymbolName, SYMBOL_ASK);
   double bid = SymbolInfoDouble(InpSymbolName, SYMBOL_BID);
   double point = SymbolInfoDouble(InpSymbolName, SYMBOL_POINT);
   
   if(point == 0) return;
   double currentSpread = (ask - bid) / point;
   
   if(currentSpread > InpMaxSpreadPoints)
     {
      Print("[EXECUTION BLOCKED] Spread (", currentSpread, ") exceeds maximum limit input parameter threshold.");
      return;
     }
     
   // --- Order Router Gateway Execution ---
   if(tradeAction == "BUY")
     {
      ExecuteMarketOrder(ORDER_TYPE_BUY);
     }
   else if(tradeAction == "SELL")
     {
      ExecuteMarketOrder(ORDER_TYPE_SELL);
     }
  }

//+------------------------------------------------------------------+
//| Routes order execution configurations to broker servers natively |
//+------------------------------------------------------------------+
void ExecuteMarketOrder(ENUM_ORDER_TYPE orderType)
  {
   MqlTradeRequest request;
   MqlTradeResult  result;
   
   // Zero out arrays completely to maintain memory isolation stability
   ZeroMemory(request);
   ZeroMemory(result);
   
   request.action       = TRADE_ACTION_DEAL;
   request.symbol       = InpSymbolName;
   request.volume       = InpLotSize;
   request.type         = orderType;
   request.magic        = InpMagicNumber;
   request.price        = (orderType == ORDER_TYPE_BUY) ? SymbolInfoDouble(InpSymbolName, SYMBOL_ASK) : SymbolInfoDouble(InpSymbolName, SYMBOL_BID);
   request.deviation    = InpSlippagePoints;
   request.type_filling = ORDER_FILLING_FOK; // Fill-Or-Kill processing structure for synthetics
   
   Print("[EXPERT ORDER SENT] Transmitting trade execution matrix to broker router...");
   
   if(!OrderSend(request, result))
     {
      Print("[CRITICAL] Order execution rejected by terminal engine. Error code: ", GetLastError());
     }
   else
     {
      Print("[SUCCESS] Order filled. Deal Ticket Reference ID: #", result.deal, " | Executed Price: ", result.price);
     }
  }

//+------------------------------------------------------------------+
//| Tracks position count parameters to mitigate execution risk      |
//+------------------------------------------------------------------+
int CountActiveSystemPositions()
  {
   int totalActive = 0;
   int totalPositions = PositionsTotal();
   
   for(int i = 0; i < totalPositions; i++)
     {
      string positionSymbol = PositionGetSymbol(i);
      ulong positionMagic = PositionGetInteger(POSITION_MAGIC);
      
      if(positionSymbol == InpSymbolName && positionMagic == InpMagicNumber)
        {
         totalActive++;
        }
     }
   return totalActive;
  }
//+------------------------------------------------------------------+